import json
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from video_compare_data.cli import main
from video_compare_data.comparison import ReferenceLibrary
from video_compare_data.isc21_backfill import backfill_isc21
from video_compare_data.sscd import DecodedFrames
from video_compare_data.vector_search import MilvusFrameIndex


def test_cli_selects_only_isc21_and_forwards_mps_option(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JOBS_DIR", str(tmp_path / "jobs"))
    with (
        patch("video_compare_data.cli.load_config"),
        patch("video_compare_data.cli.RemoteStorage.from_env", return_value=None),
        patch("video_compare_data.cli.MilvusFrameIndex.from_env") as make_index,
        patch("video_compare_data.cli.ReferenceLibrary") as library,
        patch("video_compare_data.cli.backfill_isc21", return_value=2) as backfill,
    ):
        monkeypatch.setenv("REFERENCE_DB", str(tmp_path / "reference-library.sqlite3"))
        assert main(["index-isc21", "--fuse-isc21-mps"]) == 0

    make_index.assert_called_once_with(tmp_path / "jobs", asset_locations=False, fuse_isc21_mps=True)
    backfill.assert_called_once_with(make_index.return_value, tmp_path / "reference-library.sqlite3", None)
    library.assert_not_called()
    assert json.loads(capsys.readouterr().out) == {"ok": True, "indexed_episodes": 2}


def test_backfill_resumes_and_keeps_other_index_collections_and_markers(tmp_path, monkeypatch):
    pytest.importorskip("pymilvus")
    monkeypatch.setenv("MILVUS_URI", "http://127.0.0.1:19530")
    monkeypatch.setenv("MILVUS_COLLECTION_PREFIX", "isolated")
    monkeypatch.setenv("SSCD_MODEL", "sscd.pt")
    monkeypatch.setenv("ISC21_MODEL", "isc21.pt")
    db_path = tmp_path / "reference-library.sqlite3"
    library = ReferenceLibrary(db_path)
    manifest = {
        "source": {"filename": "ref.mp4", "sha256": "source"}, "media": {"duration_s": 2},
        "visual": {"sampling_fps": 2, "frames": [{"timestamp_s": 0}, {"timestamp_s": 0.5}]},
        "text_timeline": [],
    }
    for episode_id in ("existing", "first", "second"):
        library.add(episode_id, "参考剧", episode_id, manifest)

    encoder = Mock(version="model", dimensions=256, frame_stride=2)
    encoder.decode.return_value = DecodedFrames([0], b"")
    encoder.encode_decoded.side_effect = lambda *_: iter([(0, [1.] + [0.] * 255)])
    collection = "isolated_isc21_model"

    def marker_rows():
        with closing(library.connect()) as db:
            return {tuple(row) for row in db.execute("SELECT index_key, episode_id FROM visual_indexed_episode")}

    with (
        patch("video_compare_data.vector_search.ISC21Encoder", return_value=encoder),
        patch("video_compare_data.vector_search.SSCDEncoder") as sscd,
        patch("pymilvus.MilvusClient") as make_client,
        patch.object(MilvusFrameIndex, "_validate_collection"),
    ):
        client = make_client.return_value
        client.has_collection.return_value = True
        probe = MilvusFrameIndex.from_env(tmp_path)
        probe.initialize(isc21_only=True)
        key = probe.isc21_key
        original = {("dhash", "first"), ("sscd", "first"), (key, "existing")}
        with closing(library.connect()) as db, db:
            db.executemany("INSERT INTO visual_indexed_episode VALUES (?, ?)", original)
        client.reset_mock()
        client.upsert.side_effect = [{}, OSError("write failed")]
        with pytest.raises(OSError, match="write failed"):
            backfill_isc21(MilvusFrameIndex.from_env(tmp_path), db_path)
        assert marker_rows() == original | {(key, "first")}

        client.upsert.side_effect = None
        assert backfill_isc21(MilvusFrameIndex.from_env(tmp_path), db_path) == 1
        assert backfill_isc21(MilvusFrameIndex.from_env(tmp_path), db_path) == 0

    assert marker_rows() == original | {(key, "first"), (key, "second")}
    assert {call.args[0] for call in client.has_collection.call_args_list} == {collection}
    assert {call.args[0] for call in client.load_collection.call_args_list} == {collection}
    assert [(call.args[0], call.args[1][0]["frame_id"]) for call in client.upsert.call_args_list] == [
        (collection, "first:0"), (collection, "second:0"), (collection, "second:0"),
    ]
    client.flush.assert_called_once_with(collection, timeout=60)
    client.create_collection.assert_not_called()
    sscd.assert_not_called()
