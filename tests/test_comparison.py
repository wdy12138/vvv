import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from video_compare_data.comparison import ReferenceLibrary, compare_reference
from video_compare_data.vector_search import MilvusFrameIndex


class ComparisonTest(unittest.TestCase):
    def test_mirror_requires_a_monotonic_chain_and_retains_both_offsets(self):
        rng = random.Random(10)
        descriptors = [f"{rng.getrandbits(64):016x}" for _ in range(5)]
        query = {
            "sha256": "query", "fps": 1, "duration_s": 5, "text": [],
            "frames": [
                {"timestamp_s": i, "dhash64": f"{rng.getrandbits(64):016x}", "mirror_dhash64": value}
                for i, value in enumerate(descriptors)
            ],
        }
        reference = {
            "sha256": "reference", "fps": 1, "duration_s": 21, "text": [],
            "frames": [{"timestamp_s": i + 9, "dhash64": value} for i, value in enumerate(descriptors)],
        }
        hit, = compare_reference(query, reference, {"id": "ref"})
        self.assertEqual(hit["kinds"], ["mirror"])
        self.assertEqual(hit["query"], {"start_s": 0, "end_s": 5})
        self.assertEqual(hit["reference"], {"start_s": 9, "end_s": 14})
        self.assertEqual(hit["preview"]["frame_count"], 125)
        reference["frames"].pop()
        reference["frames"].pop()
        reference["frames"].pop()
        self.assertEqual(compare_reference(query, reference, {}), [])

    def test_short_stock_line_is_not_a_match(self):
        same = {"start_s": 0, "end_s": 1, "text": "今天大家一起吃饭", "source": "asr"}
        query = {"sha256": "query", "fps": 1, "duration_s": 4, "text": [same], "frames": []}
        self.assertEqual(compare_reference(query, query | {"sha256": "other"}, {}), [])

    def test_sscd_anchors_fit_playback_speed_and_deduplicate_rotations(self):
        query = {"sha256": "query", "fps": 1, "duration_s": 5, "text": []}
        reference = query | {"sha256": "reference", "duration_s": 100}
        anchors = [
            {"query_s": q, "reference_s": r, "distance": .05, "metric": "cosine_distance"}
            for q, r in ((0, 40), (2, 43), (4, 46), (2, 89))
        ]
        hit, = compare_reference(query, reference, {}, anchors={"sscd": anchors + anchors[:3]})
        self.assertEqual(hit["kinds"], ["sscd"])
        self.assertEqual(hit["anchor_count"], 3)
        self.assertEqual(hit["reference_rate"], 1.5)
        self.assertEqual(hit["reference"], {"start_s": 40, "end_s": 47.5})
        self.assertEqual(hit["preview"]["duration_s"], 5)

    def test_index_retries_only_pending_episodes_and_keeps_exact_matches(self):
        index = Mock()
        index.key = "tests"
        index.initialize.return_value = False
        index.find.return_value = {}
        manifest = {
            "source": {"filename": "video.mp4", "sha256": "same"},
            "media": {"duration_s": 2},
            "visual": {"sampling_fps": 1, "frames": [{"timestamp_s": 0}]},
            "text_timeline": [],
        }
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            library.add("ref-1", "剧一", "一", manifest)
            library.add("ref-2", "剧二", "一", manifest)
            index.add.side_effect = [None, OSError("offline"), None]
            with self.assertRaises(OSError):
                library.sync_index()
            self.assertEqual(library.sync_index(), 1)
            self.assertEqual(index.add.call_count, 3)
            report = library.compare(manifest, "query")
            self.assertEqual(report["visual_backend"], "milvus")
            self.assertEqual(report["hit_count"], 2)
            self.assertTrue(all(hit["kinds"] == ["identical"] for hit in report["hits"]))

            index.find.side_effect = OSError("offline")
            with self.assertLogs("video_compare_data.comparison", level="ERROR"):
                report = library.compare(manifest, "query")
            self.assertEqual(report["visual_backend"], "sqlite")
            self.assertEqual(report["hit_count"], 2)
            self.assertTrue(report["warnings"])

    def test_milvus_indexes_original_bytes_and_returns_both_anchor_metrics(self):
        with tempfile.TemporaryDirectory() as root:
            index = MilvusFrameIndex("http://localhost:19530", Path(root))
            index.client = Mock()
            index.encoder = Mock()
            index.sscd_name = "test_sscd"
            vector = [1.] + [0.] * 511
            index.encoder.encode.side_effect = [[(2, vector)], [(2, vector)]]
            payload = {"fps": 1, "frames": [{
                "timestamp_s": 2, "dhash64": "0102030405060708", "mirror_dhash64": "0807060504030201",
            }]}
            index.add("reference", "episode.mp4", payload)
            writes = index.client.upsert.call_args_list
            self.assertEqual(len(writes), 2)
            self.assertEqual(writes[0].args[1], [{
                "frame_id": "reference:0", "episode_id": "reference", "timestamp_s": 2,
                "vector": bytes.fromhex("0102030405060708"),
            }])
            entity = {"episode_id": "reference", "timestamp_s": 10.5}
            index.client.search.side_effect = [
                [[{"entity": entity, "distance": 9}]],
                [[{"entity": entity, "distance": 10}]],
                [[{"entity": entity, "distance": 1}]],
            ]
            anchors = index.find("query", "clip.mp4", payload)["reference"]
            self.assertEqual(set(anchors), {"visual", "sscd"})
            self.assertEqual(anchors["visual"][0]["distance"], 9)
            self.assertEqual(anchors["sscd"][0]["metric"], "cosine_distance")
            self.assertEqual(anchors["sscd"][0]["reference_s"], 10.5)
            requests = index.client.search.call_args_list
            self.assertEqual(requests[1].kwargs["data"], [bytes.fromhex("0807060504030201")])
            self.assertEqual(requests[2].kwargs["search_params"]["metric_type"], "COSINE")
