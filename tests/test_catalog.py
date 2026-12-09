import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from video_compare_data.catalog import clean_metadata, get_series, search_catalog, update_series
from video_compare_data.comparison import ReferenceLibrary


class CatalogMigrationTest(unittest.TestCase):
    def test_existing_rows_grouped_and_remain_searchable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.db"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("""
                    CREATE TABLE reference_video (
                        id TEXT PRIMARY KEY, title TEXT, episode TEXT, filename TEXT,
                        duration_s REAL, frame_count INTEGER, text_count INTEGER,
                        thumbnail TEXT, features TEXT
                    )
                """)
                for number in (10, 2):
                    db.execute("INSERT INTO reference_video VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                               (str(number), "江上来信", f"第 {number} 集", "video.mp4", 5, 5, 0, None, "{}"))
            library = ReferenceLibrary(path)
            # Initializing the same existing database again must not create either records or dates.
            library = ReferenceLibrary(path)
            with closing(library.connect()) as db:
                page = search_catalog(db, "信", 1)
                series = get_series(db, page["items"][0]["id"])
                self.assertEqual(page["stats"]["series"], 1)
                self.assertIsNone(series["created_at"])
                self.assertEqual([item["id"] for item in series["episodes"]], ["2", "10"])
                with db:
                    self.assertTrue(update_series(db, series["id"], clean_metadata({
                        "actors": "演员甲、演员乙", "current_episodes": "0", "completion_status": "ongoing",
                    }), title="归来一信"))
                self.assertEqual(search_catalog(db, "归 演员乙", 1)["total"], 1)
                self.assertEqual(search_catalog(db, "江 演员乙", 1)["total"], 0)
                updated = get_series(db, series["id"])
                self.assertEqual(updated["metadata"]["current_episodes"], 0)
                self.assertEqual(updated["metadata"]["completion_status"], "ongoing")
            self.assertEqual(len(library.list()), 2)
            self.assertEqual({item["title"] for item in library.list()}, {"归来一信"})

    def test_append_by_series_id_saves_changes_and_preserves_first_ingest(self):
        manifest = {
            "source": {"filename": "video.mp4", "sha256": "test"},
            "media": {"duration_s": 5},
            "visual": {"sampling_fps": 1, "frames": []},
            "text_timeline": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            library = ReferenceLibrary(Path(directory) / "catalog.db")
            first = "2026-12-08T03:00:00Z"
            latest = "2026-12-08T04:00:00Z"
            with patch("video_compare_data.comparison.now_iso", return_value=first):
                library.add("one", "江上来信", "第 1 集", manifest, {"description": "旧简介", "actors": ["演员甲"]})
                library.add("other", "另一部剧", "", manifest)
            with closing(library.connect()) as db:
                series_id = search_catalog(db, "江上", 1)["items"][0]["id"]
                with patch("video_compare_data.catalog.now_iso", return_value=latest):
                    library.add("two", None, "第 2 集", manifest, {"description": ""}, "series-cover.png",
                                series_id=series_id)
                    with self.assertRaises(sqlite3.IntegrityError):
                        library.add("three", "另一部剧", "第 3 集", manifest, series_id=series_id)
                result = get_series(db, series_id)
                self.assertEqual([item["id"] for item in result["episodes"]], ["one", "two"])
                self.assertEqual(result["title"], "江上来信")
                self.assertEqual(result["metadata"], {"description": "", "actors": ["演员甲"]})
                self.assertEqual(result["cover"], {"job_id": "two", "path": "series-cover.png"})
                self.assertEqual(result["created_at"], first)
                self.assertEqual(result["updated_at"], latest)
