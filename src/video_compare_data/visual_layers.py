"""Find unexplained intervals and overlays on a verified background clock."""

from __future__ import annotations

from itertools import groupby

from .visual_rescue import QUERY_FPS, sampled_images


def _runs(mask):
    for active, group in groupby(enumerate(mask), key=lambda item: item[1]):
        if active:
            indices = [i for i, _ in group]
            if len(indices) >= 3:
                yield indices[0], indices[-1] + 1


def residual_views(query, reference, offset, width, height, *, reference_stride=1):
    import cv2
    import numpy as np

    if not query or not reference:
        return []
    start = min(query)
    frames = np.stack(list(query.values()))
    slots = (np.arange(len(frames)) + start) * reference_stride
    ref = np.stack(list(reference.values()))
    # Infer one common playback clock. Independent per-frame nearest neighbours
    # could erase the very insert we are trying to find.
    fps = QUERY_FPS * reference_stride
    anchor = round(offset * fps) - min(reference)
    best = None
    for delta in range(anchor - fps, anchor + fps + 1):
        idx = slots + delta
        valid = (idx >= 0) & (idx < len(ref))
        if valid.sum() < len(frames) * 0.6:
            continue
        errors = cv2.absdiff(frames[valid, ::6, ::6], ref[idx[valid], ::6, ::6])
        costs = errors.reshape(valid.sum(), -1).mean(axis=1)
        support = np.maximum(0, 15 - costs).sum()
        if best is None or support > best[0]:
            best = support, idx, valid
    if best is None or best[0] < 4 * len(frames):
        return []
    _, idx, valid = best
    # One sample of jitter covers independently encoded frame rates and cuts.
    samples = [ref[(idx + jitter).clip(0, len(ref) - 1)] for jitter in (0, -1, 1)]
    errors = np.stack([cv2.absdiff(frames, sample) for sample in samples])
    costs = errors.mean(axis=(2, 3))
    selected = (costs + np.array([0, 1, 1])[:, None]).argmin(axis=0)
    diff = errors[selected, np.arange(len(frames))]
    area = (diff > 22).mean(axis=(1, 2))
    normal = valid & (area < 0.05)
    if normal.sum() < max(3, len(frames) * 0.32):
        return []
    proposals = []
    for lo, hi in _runs(valid & (area > 0.44)):
        proposals.append((None, lo, hi))
    for lo, hi in _runs(valid & (area >= 0.035) & (area <= 0.44)):
        mask = ((diff[lo:hi] > 18).mean(axis=0) >= 0.5).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        rects = cv2.connectedComponentsWithStats(closed)[2][1:]
        if not len(rects):
            continue
        x, y, w, h, count = map(int, max(rects, key=lambda rect: rect[4]))
        side = mask.shape[0]
        if min(w, h) < side * 0.1 or count < 0.72 * w * h or w * h > 0.60 * mask.size:
            continue
        inside = mask[y : y + h, x : x + w].sum()
        if inside < max(0.42 * w * h, 0.78 * mask.sum()):
            continue
        box = tuple(
            2 * round(v * scale / (2 * side))
            for v, scale in ((x, width), (y, height), (w, width), (h, height))
        )
        left, top, bw, bh = box
        proposals.append(
            ((left, top, min(bw, width - left), min(bh, height - top)), lo, hi)
        )
    proposals.sort(key=lambda p: p[1] - p[2])
    return [
        (box, (start + lo) / QUERY_FPS, (start + hi) / QUERY_FPS)
        for box, lo, hi in proposals[:3]
    ]


def background_views(path, source, duration, hits):
    import cv2

    from .visual_geometry import open_video

    # A small crop alone cannot explain the rest of the canvas.
    whole = []
    for hit in hits:
        region = hit.get("query_region")
        span = hit["query"]["end_s"] - hit["query"]["start_s"]
        if (
            region
            and region["width"] * region["height"]
            < 0.96 * region["frame_width"] * region["frame_height"]
        ):
            continue
        if "identical" in hit["kinds"]:
            return []
        if (
            span >= 0.4 * duration
            and hit["score"] >= 83
            and 0.9 <= hit.get("reference_rate", 1) <= 1.1
        ):
            whole.append((span * hit["score"], hit))
    if not whole:
        return []
    hit = max(whole, key=lambda item: item[0])[1]
    ref = hit["reference_video"]["id"]
    row, ref_path = source(ref)
    if not ref_path:
        return []
    offset = hit["reference"]["start_s"] - hit["query"]["start_s"]
    query = sampled_images(path, 0, duration, QUERY_FPS, side=96)
    # A reference sampled more densely than the query avoids motion residuals
    # between independently encoded frames without increasing model inference.
    stride = 3
    reference = sampled_images(
        ref_path,
        max(0, offset - 1.2),
        min(row["duration_s"], offset + duration + 1.2),
        QUERY_FPS * stride,
        side=96,
    )
    with open_video(path) as cap:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    views = residual_views(
        query, reference, offset, width, height, reference_stride=stride
    )
    return [(ref, width, height, *view) for view in views]
