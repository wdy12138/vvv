import pytest

from video_compare_data.visual_trace import corroborated_window, hypotheses, trace


def test_consistent_weak_offsets_outrank_one_strong_neighbor():
    def point(q, r, similarity):
        return {"query_s": q, "reference_s": r, "similarity": similarity, "rank": 1}

    votes = {
        "reference": {"isc21_vote": [point(q, q + 23, 0.32) for q in (0, 2, 5, 9)]},
        "unrelated": {"sscd_vote": [point(4, 91, 0.80)]},
    }
    _, ref, offset, _ = hypotheses(votes)[0]
    assert (ref, offset) == ("reference", 23)


def test_corroboration_requires_matching_times_and_both_ends():
    def anchors(begin, end, offset):
        return [
            {"query_s": q, "reference_s": q + offset, "sample_stride": 2}
            for q in range(begin, end)
        ]

    assert corroborated_window(
        {"a": {"sscd": anchors(0, 10, 41), "isc21": anchors(0, 10, 41)}}, 10.0, 2.0
    )
    assert not corroborated_window(
        {"a": {"sscd": anchors(0, 10, 41), "isc21": anchors(2, 10, 41)}}, 10.0, 2.0
    )
    assert not corroborated_window(
        {"a": {"sscd": anchors(0, 10, 41), "isc21": anchors(0, 10, 3)}}, 10.0, 2.0
    )


def test_crop_trace_respects_a_cut_to_unrelated_content():
    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(751)
    ref = {
        i: cv.resize(rng.integers(0, 256, (18, 18), dtype=np.uint8), (64, 64))
        for i in range(55, 83)
    }
    query = {
        q: cv.resize(ref[60 + q][14:40, 34:60], (64, 64))
        if 4 <= q < 12
        else rng.integers(0, 256, (64, 64), dtype=np.uint8)
        for q in range(20)
    }
    seeds = [(1.0, q, q + 15.0, "sscd") for q in (1.0, 2.0)]
    points = trace(query, ref, 15.0, seeds)
    assert points[0][:2] == (1.0, 16.0)
    assert points[-1][:2] == (2.75, 17.75)


def test_existing_frame_hashes_distinguish_a_moving_crop_from_wrong_times():
    cv = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from video_compare_data.crop_hash import CropHashQuery
    from video_compare_data.ffmpeg_service import FFmpegService

    rng = np.random.default_rng(81)
    originals = [
        cv.resize(rng.integers(0, 256, (11, 11), dtype=np.uint8), (64, 64))
        for _ in range(48)
    ]
    query = {i: cv.resize(originals[12 + i][12:57, 7:52], (64, 64)) for i in range(24)}
    hashes = [
        int(
            FFmpegService._dhash(
                cv.resize(frame, (9, 8), interpolation=cv.INTER_AREA).tobytes()
            ),
            16,
        )
        for frame in originals
    ]
    matcher = CropHashQuery(query)
    matcher.references["episode"] = (
        np.arange(48) / 4 + 0.125,
        np.array(hashes, dtype=np.uint64),
        4,
    )
    times = np.arange(24)
    assert matcher.score("episode", times, 3) > matcher.score("episode", times, 0) + 3
