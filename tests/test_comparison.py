from contextlib import nullcontext
import random
import tempfile
import unittest
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

from video_compare_data.comparison import (
    ReferenceLibrary, _deduplicate_comparison_hits, _rank_visual_hits, _score_short_match, _timed_chains, compare_reference,
)
from video_compare_data.errors import CommandError
from video_compare_data.sscd import SSCDEncoder, _crop_and_fit_frame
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

    def test_binary_index_prepares_once_and_retries_new_episode_without_rescanning(self):
        index = Mock(binary_key="dhash", sscd_name=None)
        index.initialize.return_value = False
        index.find.return_value = {}
        manifest = {
            "source": {"filename": "video.mp4", "sha256": "same"},
            "media": {"duration_s": 3},
            "visual": {"sampling_fps": 2, "frames": [{"timestamp_s": 0}]},
            "text_timeline": [],
        }
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            library.add("first", "参考剧", "1", manifest)
            with patch.object(library, "sync_index", wraps=library.sync_index) as sync:
                self.assertEqual(library.prepare_binary_index(), 1)
                self.assertEqual(library.compare(manifest, "query")["visual_backend"], "milvus")
                self.assertEqual(library.compare(manifest, "query")["visual_backend"], "milvus")
                sync.assert_called_once_with(include_embeddings=False)

                library.add("second", "参考剧", "2", manifest)
                sync.reset_mock()
                index.add_binary.side_effect = [OSError("offline"), None]
                with self.assertLogs("video_compare_data.comparison", level="ERROR"):
                    self.assertEqual(library.compare(manifest, "query")["visual_backend"], "sqlite")
                self.assertEqual(library.compare(manifest, "query")["visual_backend"], "milvus")
                self.assertEqual(library.compare(manifest, "query")["visual_backend"], "milvus")
                self.assertEqual(sync.call_count, 2)
                sync.assert_called_with("second", include_embeddings=False)
                self.assertEqual([c.args[0] for c in index.add_binary.call_args_list], ["first", "second", "second"])

    def test_visual_candidates_keep_exact_matches_and_full_library_scope(self):
        index = Mock(binary_key="dhash", sscd_name=None)
        index.initialize.return_value = False
        points = [{"query_s": t, "reference_s": t, "distance": .04} for t in range(3)]
        index.find.return_value = {ref: {"sscd": points} for ref in ("candidate", "query", "retired")}
        manifest = {
            "source": {"filename": "video.mp4", "sha256": "same"},
            "media": {"duration_s": 3},
            "visual": {"sampling_fps": 1, "frames": [{"timestamp_s": t} for t in range(3)]},
            "text_timeline": [],
        }
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            library.add("exact", "原剧", "1", manifest)
            library.add("query", "原剧", "2", manifest)
            candidate = manifest | {"source": manifest["source"] | {"sha256": "other"}}
            library.add("candidate", "原剧", "3", candidate)
            library.add("text-only", "原剧", "4", candidate | {
                "visual": {"sampling_fps": 1, "frames": []},
                "text_timeline": [{"start_s": 0, "end_s": 3, "text": "测试原创字幕", "source": "ocr"}],
            })

            report = library.compare(manifest, "query", visual_only=True)
            self.assertEqual(report["scope"], {"episodes": 3, "visual": 2, "text": 1})
            self.assertEqual([(hit["reference_video"]["id"], hit["kinds"]) for hit in report["hits"]],
                             [("exact", ["identical"]), ("candidate", ["sscd"])])

    def test_predecode_releases_index_lock_and_retries_only_unwritten_models(self):
        index = Mock()
        index.client = object()
        index.binary_key, index.key, index.isc21_key = "dhash", "sscd", "isc21"
        index.sscd_name, index.isc21_name = "sscd_collection", "isc21_collection"
        index.initialize.return_value = False
        index.add_embeddings.return_value = 1
        index.add_isc21_embeddings.side_effect = [OSError("write failed"), 1]
        manifest = {
            "source": {"filename": "video.mp4", "sha256": "source"},
            "media": {"duration_s": 3},
            "visual": {"sampling_fps": 2, "frames": [{"timestamp_s": 0}]},
            "text_timeline": [],
        }
        with tempfile.TemporaryDirectory() as root:
            library = ReferenceLibrary(Path(root) / "catalog.sqlite3", index)
            library.add("ref", "参考剧", "1", manifest)

            def decode(encoder, episode_id, filename, payload):
                self.assertFalse(library.index_lock.locked())
                self.assertEqual((episode_id, filename, payload["sha256"]), ("ref", "video.mp4", "source"))
                return encoder

            index.decode_reference.side_effect = decode
            with self.assertRaises(OSError):
                library.sync_index("ref", predecode=True)
            self.assertEqual(library.sync_index("ref", predecode=True), 1)
            self.assertEqual(library.sync_index("ref", predecode=True), 0)
            self.assertEqual([call.args[0] for call in index.decode_reference.call_args_list],
                             [index.encoder, index.isc21_encoder, index.isc21_encoder])
            index.add_binary.assert_called_once()
            index.add_embeddings.assert_called_once()
            self.assertIs(index.add_embeddings.call_args.kwargs["decoded"], index.encoder)
            self.assertIs(index.add_isc21_embeddings.call_args.kwargs["decoded"], index.isc21_encoder)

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
        contained_with_different_offset = hit("first", (5., 7.), (126., 128.), 81)
        another_source = hit("second", (3., 9.), (128., 134.), 80)
        repeated_later = hit("first", (10., 16.), (128., 134.), 79)
        alternative_window = hit("first", (3., 9.), (200., 206.), 78)

        hits = [overextended, repeated_later, nested, contained_with_different_offset, another_source,
                main, alternative_window]
        self.assertEqual(_deduplicate_comparison_hits(hits),
                         [main, another_source, repeated_later, alternative_window])

    def test_full_frame_panel_and_unlabelled_match_share_a_timeline(self):
        region = dict(id=3, x=0, y=0, width=640, height=360, frame_width=640, frame_height=360)
        outer = dict(reference_video={"id": "episode"}, score=94, kinds=["sscd"],
                     query=dict(start_s=2., end_s=8.), reference=dict(start_s=19., end_s=25.),
                     preview={"duration_s": 6.})
        inner = dict(reference_video={"id": "episode"}, score=91, kinds=["isc21"],
                     query=dict(start_s=3.4, end_s=8.), reference=dict(start_s=20.35, end_s=24.95),
                     preview={"duration_s": 4.6})
        for frame_width in (640, 641):
            for labelled in ("outer", "inner"):
                with self.subTest(frame_width=frame_width, labelled=labelled):
                    hits = {"outer": dict(outer), "inner": dict(inner)}
                    hits[labelled]["query_region"] = region | {"frame_width": frame_width}
                    merged, = _deduplicate_comparison_hits([hits["inner"], hits["outer"]])
                    self.assertEqual(merged["query"], outer["query"])
                    self.assertEqual(merged["reference"], outer["reference"])
                    self.assertEqual(merged["route_scores"], {"sscd": 94, "isc21": 91})

        for crop in (region | {"width": 638}, region | {"x": 1, "width": 639},
                     region | {"height": 180}, {"x": 0, "y": 0, "width": 640, "height": 360}):
            with self.subTest(crop=crop):
                self.assertEqual(len(_deduplicate_comparison_hits([outer | {"query_region": crop}, inner])), 2)

    def test_fusion_ranks_independent_segment_evidence_once_per_route(self):
        def hit(kind, score, start):
            return {"reference_video": {"id": "episode"}, "kinds": [kind], "score": score,
                    "preview": {"duration_s": 2}, "query": {"start_s": start, "end_s": start + 2},
                    "reference": {"start_s": start + 10, "end_s": start + 12}}

        raw = [hit("visual", 86, 0), hit("mirror", 84, 0),
               hit("sscd", 85, 2), hit("isc21", 80, 2)]
        middle, intro = _rank_visual_hits(_deduplicate_comparison_hits(raw))
        self.assertEqual(middle["route_scores"], {"sscd": 85, "isc21": 80})
        self.assertEqual(intro["route_scores"], {"dhash": 86})
        self.assertAlmostEqual(middle["rrf_score"], 2 / 61)
        self.assertAlmostEqual(intro["rrf_score"], .5 / 61)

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
            return verifier._describe(image)

        self.assertGreaterEqual(verifier._inliers(describe(query), describe(reference)), 10)
        self.assertEqual(verifier._inliers(describe(query), describe(scene(2))), 0)

    def test_crop_verification_falls_back_when_window_timestamps_do_not_align(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("optional visual-geometry dependency")

        def capture(misaligned_frame=None):
            video = Mock()
            next_frame = 0

            def seek(_, milliseconds):
                nonlocal next_frame
                next_frame = int(milliseconds / 250 + .5)
                return True

            def grab():
                nonlocal next_frame
                next_frame += 1
                return True

            def get(prop):
                if prop == cv2.CAP_PROP_FPS:
                    return 4
                if prop == cv2.CAP_PROP_POS_FRAMES:
                    return next_frame
                return (next_frame - 1) * 250 + (100 if next_frame - 1 == misaligned_frame else 0)

            def retrieve():
                return True, next_frame - 1

            def read():
                grab()
                return retrieve()

            video.set.side_effect = seek
            video.get.side_effect = get
            video.grab.side_effect = grab
            video.retrieve.side_effect = retrieve
            video.read.side_effect = read
            return video

        chain = [{"query_s": 0, "reference_s": 4}, {"query_s": 3, "reference_s": 7}]
        results = []
        for bad_frame in (None, 18):
            query, reference = capture(), capture(bad_frame)
            verifier = CropVerifier(query)
            verifier._gray_frame = verifier._describe = lambda frame: frame
            verifier._inliers = lambda q, r: 24 if q + 16 == r else 0
            results.append(verifier.verify(reference, chain, 1, query_duration=4, step=1))
            self.assertEqual(query.set.call_count, 1)
            query.read.assert_not_called()
            if bad_frame is None:
                self.assertEqual(reference.set.call_count, 1)
                reference.read.assert_not_called()
            else:
                reference.read.assert_called()
        self.assertEqual([p["reference_s"] for p in results[0]], [4, 5, 6, 7])
        self.assertEqual(results[0], results[1])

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
            def search(collection, *, data, **kwargs):
                distance = 1 if collection == index.sscd_name else 9 if data[0].startswith(b"\x01") else 10
                return [[{"entity": entity, "distance": distance}]]

            index.client.search.side_effect = search
            anchors = index.find("query", "clip.mp4", payload)["reference"]
            self.assertEqual(set(anchors), {"visual", "sscd"})
            self.assertEqual(anchors["visual"][0]["distance"], 9)
            self.assertEqual(anchors["sscd"][0]["metric"], "cosine_distance")
            self.assertEqual(anchors["sscd"][0]["reference_s"], 10.5)
            requests = index.client.search.call_args_list
            self.assertIn([bytes.fromhex("0807060504030201")], [request.kwargs["data"] for request in requests])
            sscd = next(request for request in requests if request.args[0] == index.sscd_name)
            self.assertEqual(sscd.kwargs["search_params"]["metric_type"], "COSINE")

    def test_search_returns_separate_evidence_from_both_descriptor_models(self):
        with tempfile.TemporaryDirectory() as root:
            index = MilvusFrameIndex("http://localhost:19530", Path(root))
            index.client = Mock()
            index.sscd_name, index.isc21_name = "sscd", "isc21"
            index.encoder = Mock(frame_stride=2)
            index.isc21_encoder = Mock(frame_stride=2)
            index.encoder.encode.return_value = [(0., [1.] + [0.] * 511)]
            index.isc21_encoder.encode.return_value = [(0., [1.] + [0.] * 255)]
            ready = Barrier(3, timeout=3)

            def search(collection, **kwargs):
                ready.wait()
                distance = 4 if collection == index.binary_name else .9
                return [[{"entity": {"episode_id": "reference", "timestamp_s": 9}, "distance": distance}]]

            index.client.search.side_effect = search
            searched = []
            retained = []
            query = {"fps": 2, "duration_s": 10, "frames": [{"timestamp_s": 0, "dhash64": "0102030405060708"}]}
            anchors = index.find("query", "clip.mp4", query, searched_models=searched, query_embeddings=retained)["reference"]
            self.assertEqual(searched, ["sscd", "isc21"])
            self.assertEqual(list(anchors)[:1], ["visual"])
            self.assertEqual(set(anchors) & {"visual", "sscd", "isc21"}, {"visual", "sscd", "isc21"})
            self.assertEqual(retained, index.encoder.encode.return_value)
            calls = index.client.search.call_args_list
            self.assertCountEqual([(c.args[0], len(c.kwargs["data"][0])) for c in calls],
                                  [(index.binary_name, 8), ("sscd", 512), ("isc21", 256)])

    def test_query_retries_sscd_frame_extraction_once_before_dhash_fallback(self):
        rgb = bytes(224 * 224 * 3)
        error = CommandError("ffmpeg exited with -5")
        cases = [
            ("command failure then success", [error, rgb], True),
            ("incomplete output then success", [b"", rgb], True),
            ("both attempts fail", [error, error], False),
        ]
        for scenario, attempts, recovered in cases:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as root:
                index = MilvusFrameIndex("http://localhost:19530", Path(root))
                index.client = Mock()
                index.sscd_name = "test_sscd"
                encoder = SSCDEncoder.__new__(SSCDEncoder)
                encoder.device = "cpu"
                encoder.image_size = 224
                encoder.frame_stride = 2
                encoder.crop_and_fit = False
                encoder.torch = Mock()
                encoder._infer = Mock(return_value=[[1.] + [0.] * 511])
                index.encoder = encoder
                entity = {"episode_id": "reference", "timestamp_s": 10.5}
                def search(collection, **kwargs):
                    distance = 4 if collection == index.binary_name else 1
                    return [[{"entity": entity, "distance": distance}]]

                index.client.search.side_effect = search
                payload = {"fps": 2, "frames": [{"timestamp_s": 0, "dhash64": "0102030405060708"}]}
                warnings = []
                with patch("video_compare_data.sscd.FFmpegService") as ffmpeg:
                    extract = ffmpeg.return_value.extract_rgb_samples
                    extract.side_effect = attempts
                    with self.assertLogs("video_compare_data", level="WARNING"):
                        anchors = index.find("query", "clip.mp4", payload, warnings=warnings)["reference"]
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(extract.call_args_list[0], extract.call_args_list[1])
                self.assertIn("visual", anchors)
                self.assertEqual("sscd" in anchors, recovered)
                self.assertEqual(warnings, [] if recovered else ["SSCD 暂不可用，本次画面匹配使用 dHash。"])

    def test_milvus_sscd_schema_uses_the_encoder_dimension(self):
        try:
            from pymilvus import DataType
        except ImportError:
            self.skipTest("optional Milvus dependency")

        with tempfile.TemporaryDirectory() as root:
            index = MilvusFrameIndex("http://localhost:19530", Path(root))
            index.model_path = "large.pt"
            encoder = Mock(version="large_d1024", dimensions=1024)
            with (
                patch("video_compare_data.vector_search.SSCDEncoder", return_value=encoder),
                patch("pymilvus.MilvusClient") as client_cls,
                patch.object(index, "_validate_collection") as validate,
            ):
                client = client_cls.return_value
                client.has_collection.return_value = False
                self.assertTrue(index.initialize())

            self.assertEqual(index.sscd_name, index.prefix + "_sscd_large_d1024")
            vector_fields = [call for call in client.create_schema.return_value.add_field.call_args_list
                             if call.args[0] == "vector"]
            self.assertEqual([(call.args[1], call.kwargs["dim"]) for call in vector_fields],
                             [(DataType.BINARY_VECTOR, 64), (DataType.FLOAT_VECTOR, 1024)])
            validate.assert_any_call(client, index.sscd_name, DataType.FLOAT_VECTOR, 1024, "HNSW", False)

    def test_sscd_crop_and_fit_preserves_the_picture_ratio(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("optional SSCD dependency")

        for box, expected in [((0, 25, 100, 75), (0, 20, 80, 60)), ((25, 0, 75, 100), (20, 0, 60, 80))]:
            with self.subTest(box=box):
                source = Image.new("RGB", (100, 100), (8, 8, 8))
                source.paste((200, 90, 40), box)
                fitted = _crop_and_fit_frame(source, 80)
                mask = fitted.getchannel("R").point(lambda value: 255 if value == 200 else 0)
                self.assertEqual(fitted.size, (80, 80))
                self.assertEqual(mask.getbbox(), expected)

        dark = Image.new("RGB", (100, 100), (8, 8, 8))
        dark.paste((200, 90, 40), (45, 45, 55, 55))
        self.assertEqual(_crop_and_fit_frame(dark, 80).getpixel((0, 0)), (8, 8, 8))
