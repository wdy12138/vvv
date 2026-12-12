import pytest

from video_compare_data.visual_rescue import _aligned_points, local_neighbours
from video_compare_data.visual_trace import panel_support


def test_local_window_survives_a_longer_unrelated_chain():
    votes = {
        "background": [(i + 0.08, i + 70.0, 1, "sscd", False, 0.7) for i in range(10)],
        "insert": [
            (3.25, 21.0, 1, "sscd", False, 0.37),
            (3.42, 21.0, 1, "isc21", False, 0.62),
        ],
    }
    tracks, _ = local_neighbours(votes, 0.25)
    insert = next(track for track in tracks if track[1] == "insert")
    assert abs(insert[2] - 18) < 0.5
    assert {seed[3] for seed in insert[3]} == {"sscd", "isc21"}


def test_unrelated_gap_remains_outside_a_geometric_match():
    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(452)

    def frame():
        return cv.resize(rng.integers(10, 245, (16, 16), dtype=np.uint8), (224, 224))

    query = {i: frame() for i in range(24)}
    reference = {i: frame() for i in range(27, 91)}
    for q in [*range(2, 7), *range(15, 20)]:
        reference[2 * q + 36] = query[q]
    points = _aligned_points(query, reference, 3.0, [4], [(20, (1.0, 0.0, 1.0, 0.0))])
    assert points
    assert points[0][0] <= 3 / 6
    assert points[-1][0] < 10 / 6
    assert all(abs(r - q - 3.0) < 0.1 for q, r, _ in points)


def test_panel_gate_accepts_repeated_weak_neighbours_at_the_same_offset():
    def vote(q, r):
        return {"rank": 3, "query_s": q, "reference_s": r, "similarity": 0.32}

    assert panel_support({"ep": {"sscd_vote": [vote(0, 21), vote(1, 22), vote(2, 23)]}})
    assert not panel_support(
        {"ep": {"sscd_vote": [vote(0, 11), vote(1, 32), vote(2, 20)]}}
    )


@pytest.mark.parametrize("gap", [None, 2, 7])
def test_sparse_crosscheck_requests_all_frames_if_any_sscd_instant_is_unexplained(
    tmp_path, gap
):
    from concurrent.futures import Future

    from video_compare_data.sscd import DecodedFrames, ISC21Encoder
    from video_compare_data.vector_search import MilvusFrameIndex

    encoder = object.__new__(ISC21Encoder)
    encoder.image_size = encoder.frame_stride = 1
    times = list(range(11))
    encoder.decode = lambda *a, **kw: DecodedFrames(times, bytes(3 * len(times)))
    encoder.encode_decoded = lambda job, decoded, **kw: [
        (t, ()) for t in decoded.timestamps
    ]

    index = object.__new__(MilvusFrameIndex)
    index.jobs_dir = tmp_path
    index.resolve_source = None
    batches = []

    def evidence(t):
        return {"query_s": t, "reference_s": t + 37.4, "rank": 1, "similarity": 0.9}

    def search(name, kind, metric, vectors, job, anchors, **kw):
        instants = [t for t, _ in vectors]
        batches.append(instants)
        anchors["candidate"]["isc21_vote"].extend(map(evidence, instants))

    index._search = search
    primary = Future()
    primary.set_result(
        ({"candidate": {"sscd_vote": [evidence(t) for t in times if t != gap]}}, None)
    )
    index._find_descriptor(
        "isc21",
        "collection",
        encoder,
        "request",
        "anonymous.mp4",
        {"duration_s": 11.0, "frames": [{} for _ in times], "fps": 1.0},
        tmp_path / "anonymous.mp4",
        retain=False,
        corroborating=primary,
    )
    requested = [t for group in batches for t in group]
    expected = times[::2] if gap is None else times
    assert sorted(requested) == expected


@pytest.mark.parametrize("moving", [False, True])
def test_short_clock_needs_a_distinctive_motion_or_appearance_change(
    tmp_path, monkeypatch, moving
):
    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from video_compare_data import visual_timing

    rng = np.random.default_rng(147)
    background = cv.resize(rng.integers(0, 255, (36, 36), dtype=np.uint8), (144, 144))
    shift = 71
    q = tmp_path / "unknown.mp4"
    r = tmp_path / "reference.mp4"

    def sampled(path, start, stop, fps, **kw):
        return {
            i: np.roll(
                background,
                (i - (shift if path == r else 0)) * 2 if moving else 0,
                axis=1,
            )
            for i in range(int(np.floor(start * fps)), int(np.ceil(stop * fps)))
        }

    monkeypatch.setattr(visual_timing, "sampled_images", sampled)
    monkeypatch.setattr(
        visual_timing, "_transforms", lambda *args: [(45, (1.0, 0.0, 1.0, 0.0))]
    )
    result = visual_timing._refine_clock(q, None, r, 60, 1.75, 2.75, (shift + 8) / 24)
    if moving:
        assert result == pytest.approx(shift / 24)
    else:
        assert result is None
