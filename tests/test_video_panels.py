from pathlib import Path
from unittest.mock import patch

import pytest

from video_compare_data.comparison import ReferenceLibrary, _panel_hits
from video_compare_data.video_panels import VideoPanels, _fixed_regions


def test_fixed_panels_trim_letterboxing_and_require_simultaneous_content():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    samples = np.zeros((12, 100, 100), dtype=bool)
    samples[:, 5:90, 5:40] = True
    samples[:, 30:68, 53:95] = True
    assert _fixed_regions(samples) == [(5, 5, 35, 85), (53, 30, 42, 38)]

    samples[:6, 30:68, 53:95] = False
    samples[6:, 5:90, 5:40] = False
    assert _fixed_regions(samples) == []
    assert _fixed_regions(np.ones_like(samples)) == []


def test_panels_keep_simultaneous_hits_from_the_same_reference(tmp_path):
    window = {"start_s": 0, "end_s": 4}
    hit = {"reference_video": {"id": "ref"}, "score": 90, "query": window, "reference": window,
           "kinds": ["sscd"], "anchor_count": 6, "anchors": [{"distance": .10}] * 6}
    frames = [{"timestamp_s": 0}]
    query = {"frames": frames, "text": [{"text": "台词"}], "sha256": "full", "fps": 1}
    library = ReferenceLibrary(tmp_path / "refs.sqlite3")
    layout = VideoPanels(200, 100, [(0, 0, 90, 100), (110, 0, 90, 100)])

    def compare(payload, job_id, filename, **options):
        if options.get("video_path") is None:
            assert payload is query
            return {"hits": [hit | {"kinds": ["text"]}], "hit_count": 1,
                    "warnings": [], "visual_backend": "milvus"}
        assert payload["text"] == [] and payload["sha256"] == ""
        return {"hits": [hit], "hit_count": 1, "warnings": [], "visual_backend": "milvus"}

    clips = [Path("left.mp4"), Path("right.mp4")]
    with patch("video_compare_data.comparison.FFmpegService") as ffmpeg, \
            patch.object(library, "_compare_query", side_effect=compare) as run:
        ffmpeg.return_value.crop_panels.return_value = clips
        ffmpeg.return_value.extract_analysis_frames.return_value = frames, []
        report = library._compare_panels(query, "query", "full.mp4", Path("full.mp4"), layout)

    assert report["hit_count"] == 2
    assert [row["query_region"]["id"] for row in report["hits"]] == [1, 2]
    assert [call.kwargs["index_ready"] for call in run.call_args_list] == [False, True, True]


def test_panel_filter_preserves_other_times_and_confirmed_overlapping_matches():
    def hit(ref, score, start, end, *, kinds, distance, anchor_count):
        return {"reference_video": {"id": ref}, "score": score, "query": {"start_s": start, "end_s": end},
                "kinds": kinds, "anchor_count": anchor_count, "anchors": [{"distance": distance}] * anchor_count}

    strong = hit("main", 92, 0, 6, kinds=["visual"], distance=3, anchor_count=10)
    weak = hit("unconfirmed", 78, 3, 5, kinds=["mirror"], distance=8, anchor_count=3)
    next_source = hit("next", 78, 6, 9, kinds=["visual"], distance=8, anchor_count=3)
    corroborated = hit("confirmed", 82, 3, 5, kinds=["sscd"], distance=.2, anchor_count=4)

    assert _panel_hits([strong, weak, next_source, corroborated]) == [strong, next_source, corroborated]
