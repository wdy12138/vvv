import sqlite3
import os
import tempfile
import unittest
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch

from video_compare_data.comparison import ReferenceLibrary
from video_compare_data.config import load_config, runtime_text_sources
from video_compare_data.text_search import TextIndex, dialogue_segments
from video_compare_data.text_vectors import MilvusDialogueIndex


class TextSearchTest(unittest.TestCase):
    def test_runtime_excludes_archived_recognition_from_direct_and_indexed_matching(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "reference.sqlite3"
            index_path = root / "dialogue.sqlite3"
            legacy_index = TextIndex(index_path)
            legacy_library = ReferenceLibrary(database, text_index=legacy_index)
            cue = {"text": "仓库北门第三块砖下面藏着一把生锈的钥匙。",
                   "start_s": 8., "end_s": 12.25, "source": "ocr"}
            reference = {"source": {"filename": "reference.mp4", "sha256": "reference"},
                         "media": {"duration_s": 20}, "visual": {"sampling_fps": 1, "frames": []},
                         "text_timeline": [cue]}
            legacy_library.add("old-ocr", "旧 OCR", "1", reference)
            legacy_library.add("old-asr", "旧 ASR", "1", reference | {"text_timeline": [cue | {"source": "asr"}]})
            subtitle = cue | {"source": "embedded_subtitle"}
            legacy_library.add("subtitle", "内嵌字幕", "1", reference | {"text_timeline": [subtitle]})
            legacy_library.sync_text_index()

            sources = runtime_text_sources()
            runtime_index = TextIndex(index_path, text_sources=sources)
            self.assertEqual(runtime_index.find([subtitle], "query")[0], {})
            for index in (None, runtime_index):
                library = ReferenceLibrary(database, text_index=index, text_sources=sources)
                query = reference | {"source": {"filename": "query.mp4", "sha256": "query"}}
                self.assertEqual(library.compare(query, "query")["hits"], [])
                report = library.compare(query | {"text_timeline": [subtitle]}, "query")
                self.assertEqual({hit["reference_video"]["id"] for hit in report["hits"]}, {"subtitle"})

    def test_mysql_shadow_compares_candidates_times_and_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index = TextIndex(root / "dialogue.sqlite3")
            library = ReferenceLibrary(root / "reference.sqlite3", text_index=index)
            cue = {"text": "仓库北门第三块砖下面藏着一把生锈的钥匙。",
                   "start_s": 8., "end_s": 12.25, "source": "embedded_subtitle"}
            reference = {"source": {"filename": "reference.mp4", "sha256": "reference"},
                         "media": {"duration_s": 20}, "visual": {"sampling_fps": 1, "frames": []},
                         "text_timeline": [cue]}
            library.add("episode", "样片", "一", reference)
            query = reference | {"source": {"filename": "query.mp4", "sha256": "query"},
                                 "text_timeline": [cue | {"start_s": 1.2, "end_s": 6.7, "source": "asr"}]}
            index.mysql_index = Mock()

            def same_rows(db, _, __):
                return [db.execute("SELECT * FROM dialogue_segment").fetchall()]

            with patch.object(index, "_mysql_candidates", side_effect=same_rows):
                audit = library.compare(query, "query", audit_lexical=True)["lexical_audit"]
            self.assertEqual(audit["candidates"], {"fts5": 1, "mysql_ngram": 1, "common": 1, "different_cues": 0})
            self.assertTrue(audit["final_hits_equal"])
            self.assertTrue(audit["final_times_equal"])

            with patch.object(index, "_mysql_candidates", return_value=[[]]):
                audit = library.compare(query, "query", audit_lexical=True)["lexical_audit"]
            self.assertEqual(audit["final_hit_counts"], {"fts5": 1, "mysql_ngram": 0})
            self.assertFalse(audit["final_times_equal"])

            index.lexical_backend = "mysql_ngram"
            with patch.object(index, "sync_mysql"), patch.object(index, "_mysql_candidates", side_effect=TimeoutError):
                with self.assertLogs("video_compare_data.text_search", level="ERROR"):
                    report = library.compare(query, "query")
            self.assertEqual(report["text_backend"], "fts5")
            self.assertEqual(report["hits"][0]["pairs"][0]["retrieval"], {"fts5": 1.0})

    def test_yaml_connections_override_only_filled_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("""
mysql:
  host: mysql.example.local
  port: 13306
  password: null
milvus:
  uri: "http://milvus.example.local:19530"
  token: "0099"
text_search:
  lexical_mode: shadow
""", encoding="utf-8")
            with patch.dict(os.environ, {
                "VIDEO_DATA_CONFIG": str(config), "MYSQL_HOST": "old", "MYSQL_PASSWORD": "test-env-value",
            }, clear=True):
                load_config()
                self.assertEqual(os.environ["MYSQL_HOST"], "mysql.example.local")
                self.assertEqual(os.environ["MYSQL_PORT"], "13306")
                self.assertEqual(os.environ["MYSQL_PASSWORD"], "test-env-value")
                self.assertEqual(os.environ["MILVUS_URI"], "http://milvus.example.local:19530")
                self.assertEqual(os.environ["MILVUS_TOKEN"], "0099")
                self.assertEqual(os.environ["TEXT_LEXICAL_MODE"], "shadow")

    def test_yaml_accepts_mysql_tcp_dsn_with_special_characters_in_password(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("""
mysql:
  dsn: 'video_app:sample:p@ss#word@tcp([::1]:13306)/ai_video?charset=utf8'
""", encoding="utf-8")
            with patch.dict(os.environ, {"VIDEO_DATA_CONFIG": str(config)}, clear=True):
                load_config()
                self.assertEqual(os.environ["MYSQL_HOST"], "::1")
                self.assertEqual(os.environ["MYSQL_PORT"], "13306")
                self.assertEqual(os.environ["MYSQL_DATABASE"], "ai_video")
                self.assertEqual(os.environ["MYSQL_USER"], "video_app")
                self.assertEqual(os.environ["MYSQL_PASSWORD"], "sample:p@ss#word")

    def test_yaml_accepts_milvus_address_and_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("""
milvus:
  uri: milvus.example.local:19530
  database: default
  user: video_app
  password: 'sample:p@ss#word'
""", encoding="utf-8")
            with patch.dict(os.environ, {"VIDEO_DATA_CONFIG": str(config)}, clear=True):
                load_config()
                self.assertEqual(os.environ["MILVUS_URI"], "http://milvus.example.local:19530")
                self.assertEqual(os.environ["MILVUS_DB"], "default")
                self.assertEqual(os.environ["MILVUS_TOKEN"], "video_app:sample:p@ss#word")

    def test_milvus_search_reads_named_primary_key(self):
        index = MilvusDialogueIndex("http://localhost:19530", "test-model", 512)
        index.client = Mock()
        index.client.search.return_value = [[{
            "segment_key": "key", "distance": .84, "entity": {"segment_key": "key", "episode_id": "episode"},
        }]]
        vector = Mock()
        vector.tolist.return_value = [1.] * 512
        self.assertEqual(list(index.search([vector], "query", .73)), [(0, "key", "episode", .84)])
        self.assertEqual(index.client.search.call_args.kwargs["search_params"]["metric_type"], "COSINE")

    @unittest.skipUnless(find_spec("numpy"), "requires the BGE dependencies")
    def test_milvus_backfill_preserves_fts_and_only_clears_verified_vectors(self):
        import numpy as np

        cue = {"start_s": 8., "end_s": 12.25, "source": "embedded_subtitle",
               "text": "仓库北门第三块砖下面藏着一把生锈的钥匙。"}
        query = {"start_s": 1.2, "end_s": 6.7, "source": "asr",
                 "text": "北边旧仓房的墙根藏了一把铁锁钥匙。"}
        raw_vector = np.arange(1, 513, dtype="<f4").tobytes()
        encoder = Mock(version="test-model", dimensions=512)
        vectors = Mock(key="test-collection")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dialogue.sqlite3"
            fts = TextIndex(path)
            fts.replace("episode", [cue])
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DROP INDEX dialogue_segment_key")
                db.execute("ALTER TABLE dialogue_segment DROP COLUMN segment_key")
                db.execute("UPDATE indexed_dialogue SET version = ?", (fts.lexical_version + ":test-model",))
                row_id, = db.execute("SELECT id FROM dialogue_segment").fetchone()
                db.execute("UPDATE dialogue_segment SET embedding = ?", (raw_vector,))
            index = TextIndex(path, encoder, vector_index=vectors)
            self.assertTrue(index.prepare())
            vectors.replace.side_effect = RuntimeError("Milvus write failed")
            with self.assertLogs("video_compare_data.text_search", level="ERROR"):
                self.assertFalse(index.replace("episode", [cue]))
            with closing(index.connect()) as db:
                self.assertEqual(db.execute("SELECT embedding FROM dialogue_segment").fetchone()[0], raw_vector)
            vectors.replace.side_effect = None
            self.assertTrue(index.replace("episode", [cue]))
            encoder.encode.assert_not_called()
            episode, (key,), (vector,) = vectors.replace.call_args.args
            self.assertEqual((episode, vector.tobytes()), ("episode", raw_vector))
            with closing(index.connect()) as db:
                self.assertEqual(tuple(db.execute("SELECT id, segment_key, embedding FROM dialogue_segment").fetchone()),
                                 (row_id, key, None))
                self.assertEqual(db.execute("SELECT normalized FROM dialogue_fts WHERE rowid = ?", (row_id,)).fetchone()[0],
                                 dialogue_segments([cue])[0]["normalized"])
            encoder.encode.return_value = [vector]
            vectors.search.return_value = iter([(0, key, "episode", .84)])
            hits, backend, warnings = index.find([query], "query")
            self.assertEqual((backend, warnings), ("fts5+bge", []))
            self.assertEqual(hits["episode"], [
                {"query": query, "reference": cue, "similarity": .84, "retrieval": {"bge": .84}},
            ])

    def test_plain_fts5_backfills_existing_reference_and_keeps_original_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs = root / "jobs"
            archived = jobs / "old-reference" / "output" / "subtitles"
            archived.mkdir(parents=True)
            archived.joinpath("subtitle_stream_1.vtt").write_text(
                "WEBVTT\n\n00:12.300 --> 00:17.800\n仓库北门第三块砖下面藏着一把生锈的钥匙。\n",
                encoding="utf-8",
            )
            index = TextIndex(root / "dialogue.sqlite3", jobs_dir=jobs)
            library = ReferenceLibrary(root / "reference.sqlite3", text_index=index)
            manifest = {
                "source": {"filename": "video.mp4", "sha256": "reference"},
                "media": {"duration_s": 20},
                "visual": {"sampling_fps": 1, "frames": []},
                "text_timeline": [],
            }
            library.add("old-reference", "样片", "一", manifest)
            self.assertEqual(library.sync_text_index(), (1, True))
            self.assertEqual(library.sync_text_index(), (0, True))
            query = manifest | {
                "source": {"filename": "query.mp4", "sha256": "other"},
                "text_timeline": [{
                    "text": "仓库北门第三块砖下面藏着一把生锈的钥匙。",
                    "start_s": 1.2, "end_s": 6.7, "source": "asr",
                }],
            }
            report = library.compare(query, "query")
            self.assertEqual(report["text_backend"], "fts5")
            hit, = report["hits"]
            self.assertEqual(hit["query"], {"start_s": 1.2, "end_s": 6.7})
            self.assertEqual(hit["reference"], {"start_s": 12.3, "end_s": 17.8})
            self.assertEqual(hit["pairs"][0]["retrieval"], {"fts5": 1.0})
            self.assertEqual(index.find(query["text_timeline"], "old-reference")[0], {})
