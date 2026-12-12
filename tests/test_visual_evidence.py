import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from video_compare_data.comparison import _deduplicate_comparison_hits
from video_compare_data.visual_rescue import dense_neighbours


@pytest.mark.parametrize("at,shift", [(3.75, 47), (0.5, 16), (9.25, 66)])
def test_pixel_supported_extension_preserves_independent_route_scores(at, shift):
    def hit(start, end, score, route):
        return {
            "reference_video": {"id": "same"},
            "score": score,
            "kinds": [route],
            "preview": {"duration_s": end - start},
            "query": {"start_s": start, "end_s": end},
            "reference": {"start_s": start + shift, "end_s": end + shift},
        }

    narrow = hit(at + 1, at + 3, 94, "isc21")
    wider = hit(at, at + 5, 88, "sscd")
    wider["anchors"] = [
        {
            "metric": "crop_correlation",
            "query_s": at + i / 2,
            "reference_s": at + i / 2 + shift,
            "distance": 0.1,
        }
        for i in range(10)
    ]
    (merged,) = _deduplicate_comparison_hits([narrow, wider])
    assert merged["query"] == wider["query"]
    assert set(merged["kinds"]) == {"sscd", "isc21"}
    assert merged["score"] == 94
    assert merged["route_scores"] == {"isc21": 94, "sscd": 88}


def test_supplemental_queries_exclude_the_current_episode_and_batch_in_order():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")

    class Encoder:
        image_size = 4
        batch_size = 2
        crop_and_fit = False

        def encode_decoded(self, path, decoded, **kw):
            assert len(decoded.timestamps) <= self.batch_size
            return [(t, [t]) for t in decoded.timestamps]

    class Client:
        def __init__(self):
            self.calls = []

        def search(self, name, **kw):
            self.calls.append(kw)
            return [[] for _ in kw["data"]]

    index = SimpleNamespace(
        encoder=Encoder(),
        sscd_name="ref",
        isc21_encoder=None,
        isc21_name="",
        client=Client(),
        asset_locations=True,
    )
    frames = {i: np.zeros((8, 8, 3), dtype=np.uint8) for i in (2, 5, 8, 11, 14)}
    ref = 'cur"rent'
    assert not dense_neighbours(index, Path("a.mp4"), frames, exclude_id=ref)
    assert len(index.client.calls) == 2
    for call in index.client.calls:
        assert call["filter"] == "episode_id != " + json.dumps(ref)
        assert call["data"] == [[(i + 0.5) / 6] for i in frames]


def test_episode_decode_timeout_does_not_erase_verified_anchors(monkeypatch):
    np = pytest.importorskip("numpy")
    from video_compare_data import visual_rescue as rescue
    from video_compare_data.errors import CommandError

    frames = {i: np.zeros((24, 24, 3), np.uint8) for i in range(8)}
    points = [(i / 6, 15 + i / 6, 0.92) for i in range(6)]
    monkeypatch.setattr(rescue, "sampled_images", lambda *a, **kw: frames)
    monkeypatch.setattr(rescue.WindowVerifier, "check", lambda *a, **kw: points)

    def timeout(*args):
        raise CommandError("timeout")

    monkeypatch.setattr(rescue, "gallery_offsets", timeout)

    def source(ref):
        return {
            "id": ref,
            "title": "source",
            "episode": "3",
            "duration_s": 100.0,
        }, Path("source.mp4")

    prior = [
        {
            "reference_video": {"id": "ref"},
            "query": {"start_s": 0, "end_s": 1},
            "reference": {"start_s": 15, "end_s": 16},
            "kinds": ["sscd"],
            "score": 89,
        }
    ]
    hits = rescue._verify_view(
        None,
        None,
        source,
        {"duration_s": 10, "fps": 2},
        Path("video.mp4"),
        "query",
        None,
        0,
        10,
        prior,
    )
    assert len(hits) == 1
    assert hits[0]["reference_video"]["id"] == "ref"
    assert hits[0]["query"] == {"start_s": 0.0, "end_s": 1.0}


def test_identical_query_clocks_choose_one_verified_occurrence_per_pane():
    def candidate(start, x, distance):
        return {
            "reference_video": {"id": "episode"},
            "query_region": {"x": x, "y": 20, "width": 70, "height": 80},
            "query": {"start_s": 1.25, "end_s": 2.5},
            "reference": {"start_s": start, "end_s": start + 1.25},
            "preview": {"duration_s": 1.25},
            "anchors": [{"metric": "crop_correlation", "distance": distance}] * 3,
            "score": 90,
        }

    first = candidate(11, 0, 0.03)
    other_pane = candidate(11, 100, 0.04)
    weaker = candidate(42, 0, 0.10)
    assert _deduplicate_comparison_hits([weaker, other_pane, first]) == [
        first,
        other_pane,
    ]


@pytest.mark.parametrize(
    "rate, eligible", [(0.89, False), (0.9, True), (1.1, True), (1.11, False)]
)
def test_background_rate_includes_both_endpoints(rate, eligible):
    pytest.importorskip("cv2")
    from video_compare_data.visual_layers import background_views

    seen = []

    def source(ref):
        seen.append(ref)
        return None, None

    hit = {
        "reference_video": {"id": "scene"},
        "query": {"start_s": 0, "end_s": 6},
        "reference_rate": rate,
        "score": 92,
        "kinds": ["visual"],
    }
    assert not background_views(None, source, 7.0, [hit])
    assert bool(seen) == eligible


def test_background_residual_separates_cut_and_inset_with_clock_jitter():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from video_compare_data.visual_layers import residual_views

    rng = np.random.default_rng(20)
    frames = rng.integers(0, 130, (48, 96, 96), dtype=np.uint8)
    reference = dict(enumerate(frames.copy(), 24))
    query = dict(enumerate(frames))
    assert residual_views(query, reference, 4.25, 288, 384) == []
    frames[5:10] = 208
    frames[22:31, 12:42, 40:76] = 213
    views = residual_views(query, reference, 4.25, 288, 384)
    assert ((120, 48, 108, 120), 22 / 6, 31 / 6) in views
    assert (None, 5 / 6, 10 / 6) in views


@pytest.mark.parametrize("vertical", [True, False])
def test_borderless_join_is_not_a_fixed_half_or_a_static_edge(vertical):
    np = pytest.importorskip("numpy")
    from video_compare_data.video_panels import _borderless_split

    frames = np.full((18, 100, 160), 45, np.uint8)
    frames[:, :, 61:] = 164
    assert not _borderless_split(frames)
    frames[5:, :, :61] += 40
    frames[10:, :, 61:] -= 45
    if vertical:
        assert _borderless_split(frames) == [(0, 0, 61, 100), (61, 0, 99, 100)]
    else:
        assert _borderless_split(frames.transpose(0, 2, 1)) == [
            (0, 0, 100, 61),
            (0, 61, 100, 99),
        ]
