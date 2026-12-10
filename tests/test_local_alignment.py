import pytest

from video_compare_data.comparison import _short_match_coverage
from video_compare_data.local_alignment import AlignmentWindow, LocalAlignment, weak_windows


def test_local_alignment_fills_in_an_unretrieved_frame_and_skips_a_weak_frame():
    np = pytest.importorskip("numpy")
    vectors = np.eye(6).tolist()
    query = list(enumerate(vectors[:5]))
    reference = [(40 + index, vectors[index if index != 2 else 5]) for index in range(5)]
    loaded = []

    def load(episode_id, start, end):
        loaded.append((episode_id, start, end))
        return reference

    alignment = LocalAlignment(query, 1, load)
    window = AlignmentWindow("ref", 0, 5, 1, 40)
    path = alignment.align(window, 1, .50)

    assert [(point["query_s"], point["reference_s"]) for point in path] == [(0, 40), (1, 41), (3, 43), (4, 44)]
    assert alignment.align(window, 1, .50) == path
    assert loaded == [("ref", 38, 47)]


def test_weak_window_uses_distinct_timestamps_and_keeps_a_second_source():
    point = {"query_s": 4, "reference_s": 24, "distance": .45}
    candidates = {
        "one-frame": {"sscd_candidate": [point, point]},
        "two-frames": {"sscd_candidate": [point, point | {"query_s": 5, "reference_s": 25}]},
        "covered": {"sscd_candidate": [point | {"query_s": 1, "distance": .30}]},
    }
    hits = [{"kinds": ["sscd"], "query": {"start_s": 0, "end_s": 3}}]

    assert weak_windows(candidates, hits, 10, .44) == [AlignmentWindow("two-frames", 2, 7, 1, 20)]


def test_local_alignment_does_not_hide_short_sift_candidates():
    original = {"start_s": 4, "end_s": 7}
    extended = {"start_s": 3, "end_s": 7}
    assert _short_match_coverage({"local_alignment": "weak", "kinds": ["sscd"], "query": extended}) is None
    assert _short_match_coverage({
        "local_alignment": "boundary", "pre_alignment_coverage": original, "kinds": ["sscd"], "query": extended,
    }) == original
