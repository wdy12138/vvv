from contextlib import nullcontext
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from video_compare_data.comparison import (
    ReferenceLibrary, _deduplicate_comparison_hits, _score_short_match, _timed_chains, compare_reference,
)
from video_compare_data.vector_search import MilvusFrameIndex
from video_compare_data.visual_geometry import CropVerifier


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
        index.binary_key = "tests"
        index.sscd_name = None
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
            index.add_binary.side_effect = [None, OSError("offline"), None]
            with self.assertRaises(OSError):
                library.sync_index()
            self.assertEqual(library.sync_index(), 1)
            self.assertEqual(index.add_binary.call_count, 3)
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

    def test_old_dhash_index_is_queryable_while_sscd_backfill_is_pending(self):
        index = Mock()
        index.key = "sscd"
        index.binary_key = "dhash"
        index.sscd_name = "sscd_collection"
        index.initialize.return_value = False
        index.add_embeddings.return_value = 3
        index.find.return_value = {}
        manifest = {
            "source": {"filename": "video.mp4", "sha256": "same"},
            "media": {"duration_s": 3},
            "visual": {"sampling_fps": 2, "frames": [{"timestamp_s": 0}]},
            "text_timeline": [],
        }
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            library.add("ref", "参考剧", "1", manifest)
            library.compare(manifest, "query")
            index.add_binary.assert_called_once()
            index.add_embeddings.assert_not_called()
            self.assertEqual(library.sync_index(), 1)
            index.add_binary.assert_called_once()
            index.add_embeddings.assert_called_once()

    def test_sscd_stride_retains_sample_interval_in_match_bounds(self):
        query = {"sha256": "query", "fps": 2, "duration_s": 5, "text": []}
        reference = query | {"sha256": "ref", "duration_s": 50}
        anchors = [
            {"query_s": t, "reference_s": 20 + t, "distance": .12, "sample_stride": 2}
            for t in (0, 2, 4)
        ]
        hit, = compare_reference(query, reference, {}, anchors={"sscd": anchors})
        self.assertEqual(hit["reference"], {"start_s": 20, "end_s": 25})
        self.assertEqual(hit["query"], {"start_s": 0, "end_s": 5})

    def test_geometric_chain_links_sparse_anchors_at_the_same_playback_rate(self):
        query = {"sha256": "query", "fps": 2, "duration_s": 10, "text": []}
        reference = query | {"sha256": "ref", "duration_s": 50}
        anchors = [
            {"query_s": q, "reference_s": r, "distance": .1, "sample_stride": 2, "geometry_inliers": 18}
            for q, r in ((0, 18.75), (1, 20), (2, 20.75), (5, 24.5), (6, 24.75), (7, 26), (8, 27), (9, 28))
        ]
        hit = compare_reference(query, reference, {}, anchors={"sscd": anchors})[0]
        self.assertEqual(hit["query"], {"start_s": 0, "end_s": 10})
        self.assertEqual(hit["anchor_count"], len(anchors))

    def test_adaptive_geometry_seed_uses_two_aligned_supporting_points(self):
        weak = {"query_s": 6, "reference_s": 58, "distance": .5511, "geometry_fallback": True}
        stronger = {"query_s": 7, "reference_s": 59, "distance": .3088}
        support = {"query_s": 8, "reference_s": 60, "distance": .4089}

        def seeds(*points):
            return _timed_chains(list(points), 1, stagger_unit_rate=True, adaptive_distance=.50)

        self.assertTrue(seeds(weak, stronger, support))
        self.assertFalse(seeds(weak, stronger, support | {"distance": .49}))
        self.assertFalse(seeds(weak, stronger, support | {"query_s": 7}))
        self.assertFalse(seeds(weak, stronger, support | {"reference_s": 80}))
        self.assertFalse(seeds(weak | {"distance": .59}, stronger, support | {"distance": .20}))

    def test_comparison_uses_only_verified_adaptive_points_after_a_miss(self):
        index = Mock()
        index.find.return_value = {"reference": {"sscd_candidate": [], "sscd_fallback": []}}
        query = {
            "source": {"filename": "query.mp4", "sha256": "query"},
            "media": {"duration_s": 10},
            "visual": {"sampling_fps": 2, "frames": [{"timestamp_s": 0}]},
            "text_timeline": [],
        }
        points = [
            {"query_s": q, "reference_s": q, "distance": .12, "geometry_inliers": 30,
             "geometry_fallback": True, "sample_stride": 2}
            for q in range(4, 9)
        ]
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            library.add("reference", "参考剧", "1", query | {"source": {"filename": "ref.mp4", "sha256": "ref"}})
            with patch.object(library, "sync_index"), patch.object(library, "_verify_crop_candidates") as verify:
                verify.side_effect = [{}, {"reference": points}]
                hit, = library.compare(query, "query")["hits"]
                self.assertTrue(verify.call_args.kwargs["adaptive"])
                self.assertEqual(hit["kinds"], ["sscd"])
                self.assertTrue(all(point["geometry_fallback"] for point in hit["anchors"]))

                verify.reset_mock(side_effect=True)
                verify.return_value = {}
                index.find.return_value["reference"]["sscd_fallback"] = points
                self.assertEqual(library.compare(query, "query")["hits"], [])

                library.add("identical", "相同视频", "1", query)
                verify.reset_mock()
                hit, = library.compare(query, "query")["hits"]
                self.assertEqual(hit["kinds"], ["identical"])
                self.assertEqual(verify.call_count, 1)

    def test_short_probe_adds_an_independent_source_inside_an_uncovered_interval(self):
        index = Mock()
        index.find.return_value = {
            "tail": {"sscd_probe": [{"query_s": 3., "reference_s": 18., "similarity": .40}]},
        }
        query = {
            "source": {"filename": "query.mp4", "sha256": "query"},
            "media": {"duration_s": 4},
            "visual": {"sampling_fps": 2, "frames": [{"timestamp_s": 0}]},
            "text_timeline": [],
        }
        first = [{"query_s": float(q), "reference_s": q + 10., "distance": .10, "sample_stride": 2}
                 for q in range(3)]
        index.find.return_value["head"] = {"sscd": first}
        tail = [{"query_s": 3 + q / 4, "reference_s": 18 + q / 4, "distance": .12,
                 "geometry_inliers": 40, "geometry_short": True} for q in range(4)]
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            for ref in ("head", "tail"):
                library.add(ref, ref, "1", query | {"source": {"filename": f"{ref}.mp4", "sha256": ref},
                                                       "media": {"duration_s": 30}})
            with patch.object(library, "sync_index"), patch.object(library, "_comparison_source", return_value="video"), \
                 patch("video_compare_data.comparison.open_video", side_effect=lambda path: nullcontext(path)), \
                 patch("video_compare_data.comparison.CropVerifier") as verifier:
                verifier.return_value.verify_short_match.return_value = tail
                report = library.compare(query, "query")
                self.assertEqual({hit["reference_video"]["id"] for hit in report["hits"]}, {"head", "tail"})
                match = next(hit for hit in report["hits"] if hit["reference_video"]["id"] == "tail")
                self.assertEqual(match["query"], {"start_s": 3., "end_s": 4.})
                self.assertEqual(match["reference"], {"start_s": 18., "end_s": 19.})

                verifier.return_value.verify_short_match.return_value = []
                report = library.compare(query, "query")
                self.assertEqual([hit["reference_video"]["id"] for hit in report["hits"]], ["head"])

    def test_short_match_score_accounts_for_the_denser_sampling(self):
        self.assertLess(_score_short_match(87, 9), 83)
        self.assertLess(_score_short_match(91, 12), 90)
        self.assertEqual(_score_short_match(90, 40), 90)

    def test_report_collapses_repeated_windows_but_keeps_distinct_segments(self):
        def hit(ref, query_span, reference_span, score):
            qs, qe = query_span
            rs, re = reference_span
            return {"reference_video": {"id": ref}, "score": score, "preview": {"duration_s": qe - qs},
                    "query": {"start_s": qs, "end_s": qe}, "reference": {"start_s": rs, "end_s": re}}

        main = hit("first", (3., 9.), (128., 134.), 90)
        overextended = hit("first", (3., 9.), (128., 134.85), 84)
        nested = hit("first", (5.25, 7.5), (131.25, 133.5), 82)
        another_source = hit("second", (3., 9.), (128., 134.), 80)
        repeated_later = hit("first", (10., 16.), (128., 134.), 79)
        alternative_window = hit("first", (3., 9.), (200., 206.), 78)

        hits = [overextended, repeated_later, nested, another_source, main, alternative_window]
        self.assertEqual(_deduplicate_comparison_hits(hits),
                         [main, another_source, repeated_later, alternative_window])

    def test_geometry_checks_a_scaled_crop_against_unrelated_content(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("optional visual-geometry dependency")

        def scene(seed):
            rng = random.Random(seed)
            image = np.full((360, 480), 30, dtype=np.uint8)
            for i in range(120):
                x, y = rng.randrange(15, 455), rng.randrange(15, 335)
                cv2.putText(image, str(i), (x, y), cv2.FONT_HERSHEY_SIMPLEX, .4, rng.randrange(100, 255), 1)
            return image

        reference = scene(1)
        query = cv2.resize(reference[61:313, 80:375], (352, 300))
        verifier = CropVerifier(None)

        def describe(image):
            points, descriptors = verifier.detector.detectAndCompute(image, None)
            return points, descriptors, image.shape

        self.assertGreaterEqual(verifier._inliers(describe(query), describe(reference)), 10)
        self.assertEqual(verifier._inliers(describe(query), describe(scene(2))), 0)

    def test_milvus_indexes_original_bytes_and_returns_both_anchor_metrics(self):
        with tempfile.TemporaryDirectory() as root:
            index = MilvusFrameIndex("http://localhost:19530", Path(root))
            index.client = Mock()
            index.encoder = Mock()
            index.encoder.frame_stride = 1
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
