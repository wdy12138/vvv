"""Query-local spatial and temporal verification of weak visual neighbours."""

from __future__ import annotations

import logging

from .visual_trace import SIZE, _normalized, pixels

logger = logging.getLogger(__name__)

QUERY_FPS = 6
REFERENCE_FPS = 12


def _spatial_probes(query, reference, times, offset):
    import cv2
    import numpy as np

    probes = []
    for slot in times:
        if slot not in query:
            continue
        center = (slot + 0.5) / QUERY_FPS + offset
        indices = [
            i for i in reference if abs((i + 0.5) / REFERENCE_FPS - center) <= 1.25
        ]
        if not indices:
            continue
        # Lay frames side by side so OpenCV can search the whole temporal neighbourhood
        # in one template operation. Exclude placements crossing a frame boundary.
        strip = np.hstack([reference[i] for i in indices] + [reference[indices[-1]]])
        for scale in (64, 57, 51, 45, 40, 35, 31, 27, 24, 21, 18, 15):
            small = cv2.resize(
                query[slot], (scale, scale), interpolation=cv2.INTER_AREA
            )
            if small.std() < 6:
                continue
            sim = cv2.matchTemplate(strip, small, cv2.TM_CCOEFF_NORMED)
            field = sim[:, : len(indices) * SIZE].reshape(
                sim.shape[0], len(indices), SIZE
            )
            valid = (
                field[:, :, : SIZE - scale + 1]
                .transpose(1, 0, 2)
                .reshape(len(indices), -1)
            )
            positions = valid.argmax(axis=1)
            values = valid[np.arange(len(indices)), positions]
            for i in np.argsort(values)[-2:]:
                if values[i] < 0.73:
                    continue
                y, x = divmod(int(positions[i]), SIZE - scale + 1)
                probes.append((float(values[i]), x, y, scale, indices[i] - 2 * slot))
    return sorted(probes, reverse=True)


def fine_trace(query, reference, offset, slots):
    import numpy as np

    proposals = _spatial_probes(query, reference, slots, offset)
    if not proposals:
        return []
    qslots = np.array(sorted(query))
    rslots = np.array(sorted(reference))
    qv = np.stack([_normalized(query[q]) for q in qslots])
    best_score = 0.0
    best = []
    seen = []
    for _, x, y, size, suggested_dt in proposals:
        if any(abs(x - a) + abs(y - b) + abs(size - c) <= 2 for a, b, c in seen):
            continue
        seen.append((x, y, size))
        rv = np.stack(
            [_normalized(reference[r][y : y + size, x : x + size]) for r in rslots]
        )
        dots = qv @ rv.T
        # Compare a single playback offset across the whole shot, allowing at most
        # one reference frame of jitter for independently resampled source material.
        dts = np.arange(
            round(offset * REFERENCE_FPS) - 15, round(offset * REFERENCE_FPS) + 17
        )
        target = 2 * qslots[None, :] + dts[:, None] - rslots[0]
        valid = (target >= 0) & (target < len(rslots))
        index = np.arange(len(qslots))[None, :]
        direct = dots[index, target.clip(0, len(rslots) - 1)]
        value = direct.copy()
        for phase in (-1, 1):
            value = np.maximum(
                value, dots[index, (target + phase).clip(0, len(rslots) - 1)] - 0.035
            )
        value[~valid] = -1.0
        for n, dt in enumerate(dts):
            good = np.flatnonzero(value[n] >= 0.62)
            if not len(good):
                continue
            for group in np.split(good, np.flatnonzero(np.diff(good) > 2) + 1):
                scores = value[n, group]
                if len(group) < 2 or scores.max() < 0.83 or np.median(scores) < 0.76:
                    continue
                if len(group) == 2 and (
                    group[1] - group[0] != 1 or scores.min() < 0.88
                ):
                    continue
                if not any(abs(slot - qslots[group]).min() <= 1 for slot in slots):
                    continue
                merit = float(
                    np.maximum(0.0, scores - 0.48).sum()
                    + 0.15 * direct[n, group].mean()
                )
                if merit > best_score:
                    best_score = merit
                    best = [
                        (
                            qslots[i] / QUERY_FPS,
                            (2 * qslots[i] + dt - 0.5) / REFERENCE_FPS,
                            float(value[n, i]),
                        )
                        for i in group
                    ]
        if len(seen) >= 5 or len(best) == len(query):
            break
    return best


def verify_window(query, path, duration, source_duration, offset, seeds):
    slots = list(dict.fromkeys(int(p[1] * QUERY_FPS) for p in seeds))[:3]
    if not slots:
        return []
    begin = max(0.0, min(slots) / QUERY_FPS - 0.85)
    end = min(duration, (max(slots) + 1) / QUERY_FPS + 0.85)

    def evaluate(begin, end):
        ref = pixels(
            path,
            max(0.0, offset + begin - 1.5),
            min(source_duration, offset + end + 1.5),
            fps=REFERENCE_FPS,
        )
        part = {q: f for q, f in query.items() if begin <= (q + 0.5) / QUERY_FPS < end}
        return fine_trace(part, ref, offset, slots) if ref and part else []

    pts = evaluate(begin, end)
    if pts and (
        (begin > 0.25 and pts[0][0] < begin + 0.35)
        or (end < duration - 0.25 and pts[-1][0] > end - 0.45)
    ):
        pts = evaluate(0.0, duration) or pts
    return pts


def sampled_images(
    path, start, end, fps, *, box=None, rgb=False, side=224, coarse=False
):
    import math

    import numpy as np

    from .config import AnalysisConfig
    from .utils import run_command

    first = max(0, math.floor(start * fps))
    count = math.ceil(end * fps) - first
    if count <= 0:
        return {}
    filters = []
    if box:
        x, y, w, h = box
        filters.append(f"crop={w}:{h}:{x}:{y}")
    filters += [
        f"fps={fps}",
        f"scale={side}:{side}:flags=area",
        "format=rgb24" if rgb else "format=gray",
    ]
    raw = run_command(
        [
            AnalysisConfig.from_env().ffmpeg_command,
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-threads",
            "1",
            *(["-skip_loop_filter", "all", "-flags2", "fast"] if coarse else []),
            "-ss",
            str(first / fps),
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            ",".join(filters),
            "-frames:v",
            str(count),
            "-threads:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        text=False,
        timeout_s=max(15.0, min(90.0, 6.0 + count / fps * 0.35)),
    ).stdout
    shape = (-1, side, side, 3) if rgb else (-1, side, side)
    return dict(enumerate(np.frombuffer(raw, dtype=np.uint8).reshape(shape), first))


def _keypoints(frame):
    import cv2
    import numpy as np

    points, descriptors = cv2.SIFT_create(
        nfeatures=320, contrastThreshold=0.018
    ).detectAndCompute(frame, None)
    return np.float32([p.pt for p in points]).reshape(-1, 2), descriptors


def _registration(query, reference):
    import cv2
    import numpy as np

    left, a = query
    right, b = reference
    if min(len(left), len(right)) < 5:
        return None
    pairs = cv2.BFMatcher().knnMatch(a, b, k=2)
    good = [x for x, y in pairs if x.distance < 0.82 * y.distance]
    if len(good) < 5:
        return None
    source = np.float32([left[m.queryIdx] for m in good])
    target = np.float32([right[m.trainIdx] for m in good])
    matrix, mask = cv2.estimateAffine2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.2, maxIters=250
    )
    if matrix is None or mask.sum() < 5:
        return None
    sx, sy = matrix[0, 0], matrix[1, 1]
    if (
        min(sx, sy) < 0.13
        or max(sx, sy) > 5
        or max(abs(matrix[0, 1]), abs(matrix[1, 0])) > 0.09 * max(sx, sy)
    ):
        return None
    source = source[mask.ravel() > 0]
    target = target[mask.ravel() > 0]
    if min(np.ptp(source, axis=0)) < 15:
        return None
    # Rotation and shear are poorly constrained by tiny clusters. Refit the crop and
    # translation on the inliers before extrapolating to the edge of the frame.
    axes = [
        np.linalg.lstsq(
            np.column_stack((source[:, i], np.ones(len(source)))),
            target[:, i],
            rcond=None,
        )[0]
        for i in (0, 1)
    ]
    return len(source), tuple(float(x) for scale, shift in axes for x in (scale, shift))


def _appearance(frame):
    import cv2
    import numpy as np

    image = cv2.resize(frame, (36, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = image - cv2.GaussianBlur(image, (5, 5), 1.15)

    def components(a):
        blocks = a.reshape(3, 12, 3, 12).transpose(0, 2, 1, 3).reshape(9, 144).copy()
        blocks -= blocks.mean(axis=1, keepdims=True)
        blocks /= np.maximum(6.0, np.linalg.norm(blocks, axis=1, keepdims=True))
        return blocks

    return np.concatenate(
        [components(image) * (0.55**0.5), components(detail) * (0.45**0.5)], axis=1
    )


def _aligned_points(query, reference, offset, slots, transformations):
    import cv2
    import numpy as np

    qs = np.array(sorted(query))
    rs = np.array(sorted(reference))
    if min(len(qs), len(rs)) < 2:
        return []
    qv = np.stack([_appearance(query[q]) for q in qs])
    best_value = 0.0
    points = []
    seen = set()
    for support, box in sorted(transformations, reverse=True):
        sx, dx, sy, dy = box
        key = (round(sx, 2), round(sy, 2), round(dx), round(dy))
        if key in seen:
            continue
        seen.add(key)
        matrix = np.float32([[sx, 0, dx], [0, sy, dy]])
        # Warp directly to the comparison raster. Pixel centres must be translated
        # as well as scaled when we change the sampling resolution.
        side = 72
        stride = query[qs[0]].shape[0] / side
        matrix[:, 2] += (stride - 1) * 0.5 * np.array([sx, sy])
        matrix[:, :2] *= stride
        warped = [
            cv2.warpAffine(
                reference[r],
                matrix,
                (side, side),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for r in rs
        ]
        rv = np.stack([_appearance(frame) for frame in warped])

        def photograph(images):
            return np.stack(
                [
                    cv2.resize(f, (12, 12), interpolation=cv2.INTER_AREA).ravel()
                    for f in images
                ]
            ).astype(np.int16)

        difference = abs(
            photograph([query[q] for q in qs])[:, None, :]
            - photograph(warped)[None, :, :]
        )
        # Similar poses can yield equally good normalized correlations. Compare absolute
        # tones on the unoccluded majority of the image to select the original exposure.
        fidelity = np.exp(-np.partition(difference, 86, axis=2)[:, :, 86] / 20.0)
        # Several independently matching patches survive a subtitle mask or a small overlay.
        block = np.einsum("qbd,rbd->qrb", qv, rv, optimize=False)
        sorted_blocks = np.sort(block, axis=2)
        scores = 0.55 * sorted_blocks[:, :, 2:8].mean(axis=2) + 0.45 * sorted_blocks[
            :, :, 5:8
        ].mean(axis=2)
        for dt in range(round(offset * 12) - 16, round(offset * 12) + 18):
            js = qs * 2 + dt - rs[0]
            i = np.arange(len(qs))
            valid = (js >= 0) & (js < len(rs))
            direct = scores[i, js.clip(0, len(rs) - 1)]
            vals = np.maximum.reduce(
                [
                    direct,
                    *[scores[i, (js + d).clip(0, len(rs) - 1)] - 0.04 for d in (-1, 1)],
                ]
            )
            good = np.flatnonzero(valid & (vals >= 0.56))
            if not len(good):
                continue
            breaks = []
            for k in np.flatnonzero(np.diff(good) > 3):
                gap = vals[good[k] + 1 : good[k + 1]]
                if (
                    len(gap) > 14
                    or np.median(gap) < 0.43
                    or np.quantile(gap, 0.2) < 0.32
                ):
                    breaks.append(k + 1)
            for group in np.split(good, breaks):
                values = vals[group]
                if len(group) < 2 or np.max(values) < 0.80 or np.median(values) < 0.67:
                    continue
                if len(group) == 2 and (
                    qs[group[-1]] - qs[group[0]] != 1
                    or (support < 9 and values.min() < 0.82)
                ):
                    continue
                if len(group) < 0.52 * (qs[group[-1]] - qs[group[0]] + 1):
                    continue
                if not any(abs(qs[group] - s).min() <= 1 for s in slots):
                    continue
                quality = (
                    0.72 * values
                    + 0.28 * fidelity[group, js[group].clip(0, len(rs) - 1)]
                )
                value = float(
                    np.maximum(0.0, quality - 0.44).sum() + 0.15 * direct[group].mean()
                )
                if value > best_value:
                    best_value = value
                    points = [
                        (
                            float(qs[j] / 6),
                            float((2 * qs[j] + dt - 0.5) / 12),
                            float(quality[k]),
                        )
                        for k, j in enumerate(group)
                    ]
        if len(seen) >= 3:
            break
    return points


class WindowVerifier:
    def __init__(self, frames):
        import cv2

        self.frames = {
            i: cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for i, f in frames.items()
        }
        self.features = {}

    def check(self, path, duration, offset, seeds, *, wide=False):
        slots = list(
            dict.fromkeys(
                int(p[1] * QUERY_FPS)
                for p in seeds
                if int(p[1] * QUERY_FPS) in self.frames
            )
        )[:3]
        if not slots:
            return []
        begin = min(slots) / QUERY_FPS
        end = (max(slots) + 1) / QUERY_FPS
        ref = sampled_images(
            path, max(0, offset + begin - 0.9), min(duration, offset + end + 1.0), 4
        )
        descriptions = {}
        fits = []
        for slot in slots:
            if slot not in self.features:
                self.features[slot] = _keypoints(self.frames[slot])
            expected = offset + (slot + 0.5) / QUERY_FPS
            near = sorted(
                (i for i in ref if abs((i + 0.5) / 4 - expected) < 1.0),
                key=lambda i: abs((i + 0.5) / 4 - expected),
            )
            for i in near:
                if i not in descriptions:
                    descriptions[i] = _keypoints(ref[i])
                result = _registration(self.features[slot], descriptions[i])
                if result:
                    fits.append(result)
                if fits and max(n for n, _ in fits) >= 12:
                    break
            if fits and max(n for n, _ in fits) >= 12:
                break
        if fits:
            a = min(self.frames) / QUERY_FPS
            b = (max(self.frames) + 1) / QUERY_FPS
            full = sampled_images(
                path,
                max(0, offset + a - 1.5),
                min(duration, offset + b + 1.5),
                REFERENCE_FPS,
            )
            points = _aligned_points(self.frames, full, offset, slots, fits)
            if points:
                return points
        if wide:
            import cv2

            small = {
                i: cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                for i, f in self.frames.items()
            }
            return verify_window(
                small, path, (max(small) + 1) / QUERY_FPS, duration, offset, seeds
            )
        return []


def dense_neighbours(index, path, frames, *, exclude_id=None):
    """Pool model evidence at the frame's presentation time, before temporal truncation."""
    import json
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    from .sscd import DecodedFrames

    times = [(i + 0.5) / QUERY_FPS for i in frames]

    def search(kind, encoder, collection):
        evidence = []
        for tile in (False, True) if kind == "sscd" else (False,):
            vectors = []
            items = list(frames.values())
            for start in range(0, len(items), encoder.batch_size):
                batch_frames = items[start : start + encoder.batch_size]
                images = [
                    cv2.resize(
                        np.tile(frame, (2, 2, 1)) if tile else frame,
                        (encoder.image_size, encoder.image_size),
                    )
                    for frame in batch_frames
                ]
                decoded = DecodedFrames(
                    times[start : start + len(images)], np.stack(images).tobytes()
                )
                vectors.extend(
                    encoder.encode_decoded(path, decoded, query=True, upright_only=True)
                )
            field = "timestamp_ms" if index.asset_locations else "timestamp_s"
            for begin in range(0, len(vectors), 64):
                batch = vectors[begin : begin + 64]
                hits = index.client.search(
                    collection,
                    data=[v for _, v in batch],
                    anns_field="vector",
                    filter="episode_id != " + json.dumps(exclude_id)
                    if exclude_id
                    else "",
                    limit=96,
                    output_fields=["episode_id", field],
                    search_params={"metric_type": "COSINE", "params": {"ef": 224}},
                    timeout=20,
                )
                for (q, _), nearest in zip(batch, hits):
                    for rank, hit in enumerate(nearest, 1):
                        row = hit["entity"]
                        r = row[field] / (1000 if index.asset_locations else 1)
                        evidence.append(
                            (
                                row["episode_id"],
                                q,
                                r,
                                rank,
                                kind,
                                tile,
                                float(hit["distance"]),
                            )
                        )
        return evidence

    models = [
        (k, e, n)
        for k, e, n in (
            ("sscd", index.encoder, index.sscd_name),
            ("isc21", index.isc21_encoder, index.isc21_name),
        )
        if e and not e.crop_and_fit
    ]
    by_ref = defaultdict(list)
    with ThreadPoolExecutor(max_workers=max(1, len(models))) as workers:
        futures = [workers.submit(search, *model) for model in models]
        for future in futures:
            for ref, *point in future.result():
                by_ref[ref].append(point)
    return by_ref


def local_neighbours(votes, reference_center):
    from collections import defaultdict
    from math import floor
    from statistics import median

    slabs = defaultdict(list)
    windows = []
    for ref, points in votes.items():
        clocks = defaultdict(dict)
        evidence = defaultdict(dict)
        for q, r, rank, kind, tile, sim in points:
            weight = (1.0 if kind == "sscd" else 0.80) / rank**0.72
            slab = floor(q * 2)
            route = q, kind, tile
            key = (weight, q, r, kind)
            evidence[slab][route] = max(key, evidence[slab].get(route, key))
            for shift in (0.0, 0.5):
                b = clocks[shift, floor((r + reference_center - q) / 1.4 + shift)]
                b[route] = max(key, b.get(route, key))
        per_slab = defaultdict(list)
        for bucket in clocks.values():
            seeds = sorted(bucket.values(), reverse=True)
            off = median(p[2] + reference_center - p[1] for p in seeds[:5])
            windows.append(
                (sum(p[0] for p in seeds) / len(seeds) ** 0.18, ref, off, seeds)
            )
            for slab in {floor(p[1] * 2) for p in seeds}:
                support = [p for p in seeds if abs(p[1] - (slab + 0.5) / 2) < 0.60]
                strength = max(p[0] for p in support) + 0.25 * sum(
                    p[0] for p in support[:8]
                )
                per_slab[slab].append((strength, ref, off, support))
        for slab, bucket in evidence.items():
            seeds = sorted(bucket.values(), reverse=True)
            strength = seeds[0][0] + 0.4 * sum(p[0] for p in seeds[:9])
            options = []
            for t in sorted(per_slab[slab], reverse=True):
                if all(abs(t[2] - prior[2]) >= 1.2 for prior in options):
                    options.append(t)
                if len(options) >= 4:
                    break
            slabs[slab].append((strength, ref, options))
    ranked = []
    for slab, group in slabs.items():
        for rank, (weight, ref, options) in enumerate(
            sorted(group, reverse=True)[:30], 1
        ):
            for i, (w, ref, off, seeds) in enumerate(options):
                tscore = (
                    (0.7 + weight) ** 0.6 / rank * (0.6 + w) ** 0.3 / (1 + i * 0.60)
                )
                ranked.append((tscore, ref, off, seeds))
    ranked.sort(reverse=True)
    distinct = []
    used = defaultdict(list)
    for t in ranked:
        _, ref, off, seeds = t
        if any(
            abs(off - d) < 1.1 and abs(seeds[0][1] - q) < 1.45 for d, q in used[ref]
        ):
            continue
        used[ref].append((off, seeds[0][1]))
        distinct.append(t)
    return distinct, sorted(windows, reverse=True)


def track_hit(row, points, seeds, duration):
    from math import floor
    from statistics import median

    start, r0, _ = points[0]
    end = min(duration, points[-1][0] + 1 / QUERY_FPS)
    r1 = min(row["duration_s"], points[-1][1] + 1 / QUERY_FPS)
    r0 = max(0.0, r0)
    count = max(0, floor(min(end - start, r1 - r0) * 25 + 1e-7))
    return {
        "query": {"start_s": round(start, 3), "end_s": round(end, 3)},
        "reference": {"start_s": round(r0, 3), "end_s": round(r1, 3)},
        "reference_video": {k: row[k] for k in ("id", "title", "episode")},
        "score": min(
            98, round(76 + 18 * median(p[2] for p in points) + min(4, len(points) / 5))
        ),
        "anchors": [
            {
                "query_s": round(q, 3),
                "reference_s": round(max(0.0, r), 3),
                "distance": round(1 - s, 4),
                "metric": "crop_correlation",
                "mirrored": False,
            }
            for q, r, s in points[:30]
        ],
        "kinds": list(dict.fromkeys(p[3] for p in seeds)),
        "anchor_count": len(points),
        "reference_rate": 1.0,
        "pairs": [],
        "preview": {"duration_s": count / 25, "frame_count": count, "fps": 25},
    }


def _crop_proposals(query, reference, slots):
    import cv2
    import numpy as np

    side = 32
    q = {
        i: cv2.resize(f, (side, side), interpolation=cv2.INTER_AREA)
        for i, f in query.items()
    }
    r = np.stack(
        [cv2.resize(f, (side, side), interpolation=cv2.INTER_AREA) for f in reference]
    )
    proposals = []
    for center in slots[:2]:
        nearby = [center] + [
            j
            for j in (center - 1, center + 1)
            if j in q and cv2.absdiff(q[j], q[center]).mean() < 40
        ]
        image = np.stack([q[j] for j in nearby], axis=-1)
        for start in range(0, len(r), 64):
            positions = np.arange(start, min(start + 64, len(r)))
            neighbors = np.stack(
                [r[(positions + j - center).clip(0, len(r) - 1)] for j in nearby],
                axis=-1,
            )
            strip = np.hstack([*neighbors, neighbors[-1]])
            for size in (32, 28, 24, 21, 18, 16, 14, 12, 11, 10, 9, 8):
                small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
                if small.std() < 5:
                    continue
                surface = cv2.matchTemplate(strip, small, cv2.TM_CCOEFF_NORMED)
                area = side - size + 1
                field = (
                    surface[:, : len(positions) * side]
                    .reshape(area, len(positions), side)[:, :, :area]
                    .transpose(1, 0, 2)
                    .reshape(len(positions), -1)
                )
                loc = field.argmax(axis=1)
                values = field[np.arange(len(loc)), loc]
                for t in np.argsort(values)[-3:]:
                    y, x = divmod(int(loc[t]), area)
                    proposals.append((float(values[t]), (x, y, size)))
    boxes = []
    for _, box in sorted(proposals, reverse=True):
        if box not in boxes:
            boxes.append(box)
        if len(boxes) >= 12:
            break
    return boxes


def _spatial_features(images):
    import cv2
    import numpy as np

    a = np.stack(
        [cv2.resize(f, (24, 24), interpolation=cv2.INTER_AREA) for f in images]
    ).astype(np.float32)
    values = a.reshape(-1, 3, 8, 3, 8).transpose(0, 1, 3, 2, 4)
    means = values.mean(axis=(3, 4))
    values = (values - means[:, :, :, None, None]).reshape(-1, 9, 64)
    values /= np.maximum(4.0, np.linalg.norm(values, axis=2, keepdims=True))
    return values, means.reshape(-1, 9)


def gallery_offsets(verifier, path, duration, seeds):
    import numpy as np

    if not 0 < duration <= 360:
        return []
    slots = list(
        dict.fromkeys(
            int(p[1] * QUERY_FPS)
            for p in seeds
            if int(p[1] * QUERY_FPS) in verifier.frames
        )
    )[:3]
    if not slots:
        return []
    movie = sampled_images(path, 0, duration, QUERY_FPS, side=192, coarse=True)
    if not movie:
        return []
    import cv2

    sparse_matches = []
    for slot in slots[:2]:
        if slot not in verifier.features:
            verifier.features[slot] = _keypoints(verifier.frames[slot])
    for i in range(2, len(movie), 6):
        descriptors = _keypoints(movie[i])
        for slot in slots[:2]:
            fit = _registration(verifier.features[slot], descriptors)
            if fit:
                sparse_matches.append((fit[0], (i - slot) / QUERY_FPS))
    frames = [
        cv2.resize(f, (128, 128), interpolation=cv2.INTER_AREA) for f in movie.values()
    ]
    boxes = _crop_proposals(verifier.frames, frames, slots)
    qs = np.array(
        sorted({i for s in slots for i in range(s - 2, s + 3) if i in verifier.frames})
    )
    qv, qmean = _spatial_features([verifier.frames[q] for q in qs])
    ranked = []
    for x, y, size in boxes:
        x, y, size = x * 4, y * 4, size * 4
        rv, rmean = _spatial_features([f[y : y + size, x : x + size] for f in frames])
        dots = np.einsum("qbd,rbd->qrb", qv, rv, optimize=False)
        fidelity = np.exp(-abs(qmean[:, None, :] - rmean[None, :, :]) / 26.0)
        affinity = np.sort(0.78 * dots + 0.22 * fidelity, axis=2)[:, :, 2:8].mean(
            axis=2
        )
        dts = np.arange(-max(qs), len(frames) - min(qs))
        pos = qs[:, None] + dts[None, :]
        vals = affinity[np.arange(len(qs))[:, None], pos.clip(0, len(frames) - 1)]
        vals[(pos < 0) | (pos >= len(frames))] = -1
        # A cut may bisect the probe window. It must still contain at least two matching frames.
        count = min(4, len(qs))
        score = np.sort(vals, axis=0)[-count:].mean(axis=0)
        for i in np.argsort(score)[-6:]:
            ranked.append((float(score[i]), float(dts[i] / QUERY_FPS)))
    offsets = []
    # Interleave independent geometric and photometric proposals. A repeated camera
    # setup alone cannot override the final full-resolution sequence verification.
    sparse = []
    for _, dt in sorted(sparse_matches, reverse=True):
        if all(abs(dt - old) > 1.1 for old in sparse):
            sparse.append(dt)
        if len(sparse) >= 3:
            break
    photo = []
    for _, dt in sorted(ranked, reverse=True):
        if all(abs(dt - old) > 1.1 for old in photo):
            photo.append(dt)
        if len(photo) >= 5:
            break
    sequence = photo[:1] + sparse[:2] + photo[1:] + sparse[2:]
    for dt in sequence:
        if all(abs(dt - old) > 0.65 for old in offsets):
            offsets.append(dt)
    return offsets


def _strong_hit(hit, duration):
    from statistics import median

    span = hit["query"]["end_s"] - hit["query"]["start_s"]
    distances = [
        p["distance"]
        for p in hit.get("anchors", ())
        if p.get("metric") == "crop_correlation"
    ]
    return span >= 0.75 * duration or (
        span <= 2.5 and distances and median(distances) < 0.125
    )


def _point_quality(points):
    from statistics import mean

    # Independent frame support breaks ties between repeated poses in one episode.
    return mean(p[2] for p in points) + min(0.05, len(points) * 0.006)


def _verify_view(
    index,
    db,
    source,
    query,
    path,
    job_id,
    box,
    begin,
    end,
    prior,
    *,
    speculative=False,
    focused=False,
):
    from .errors import CommandError
    from .visual_trace import trace

    duration = query["duration_s"]
    if box and min(box[2:]) < 12:
        return []
    frames = sampled_images(path, begin, end, QUERY_FPS, box=box, rgb=True)
    if len(frames) < 2:
        return []
    verifier = WindowVerifier(frames)
    verified = []
    tried = set()
    scanned = set()

    def check(ref, offset, seeds, *, wide=False):
        key = ref, round(offset * 2), int(seeds[0][1] * 2)
        if key in tried:
            return []
        tried.add(key)
        row, ref_path = source(ref)
        if not ref_path:
            return []
        try:
            points = verifier.check(
                ref_path, row["duration_s"], offset, seeds, wide=wide
            )
        except (OSError, CommandError):
            return []
        if points:
            verified.append(
                (
                    _point_quality(points),
                    track_hit(row, points, seeds, duration),
                )
            )
        return points

    def scan(ref, seeds, *, maximum=4):
        row, ref_path = source(ref)
        if ref in scanned or not ref_path:
            return
        scanned.add(ref)
        try:
            offsets = gallery_offsets(verifier, ref_path, row["duration_s"], seeds)
        except (OSError, CommandError):
            logger.warning(
                "无法扫描候选原片 %s 的时间轴，继续验证其他候选", ref, exc_info=True
            )
            return
        for offset in offsets[:maximum]:
            check(ref, offset, seeds, wide=True)

    for h in prior[:2]:
        ref = h["reference_video"]["id"]
        a, b = h["query"]["start_s"], h["query"]["end_s"]
        offset = h["reference"]["start_s"] - a
        times = [(a + b) * 0.5, a + 0.08, b - 0.09]
        kind = next((k for k in h["kinds"] if k in ("sscd", "isc21")), "visual")
        seeds = [(1.0, t, t + offset, kind) for t in times]
        points = check(ref, offset, seeds, wide=True)
        if b - a <= 2.5 and (points or h["score"] >= 85):
            scan(ref, seeds)
    if not verified:
        # A persistent panel supplies many independent frames. Densify short temporal inserts instead.
        samples = (
            {i: f for i, f in frames.items() if i % 3 == 1}
            if box and end - begin > 4
            else frames
        )
        votes = dense_neighbours(index, path, samples, exclude_id=job_id)
        tracks, windows = local_neighbours(votes, 0.5 / query["fps"])
        if box and end - begin > 4:
            tracks = windows[:6] + tracks
        limit = 10 if focused else (18 if box else 100)
        # Check inexpensive time hypotheses from independent query instants before
        # decoding an entire source episode to resolve repeated camera setups.
        pending = {}
        for i, (_, ref, offset, seeds) in enumerate(tracks[:limit]):
            found = check(ref, offset, seeds, wide=i < 2)
            if focused:
                if found:
                    # Similar poses can recur in the same episode. Verify other
                    # nearby high-ranked clocks before selecting one occurrence.
                    if _point_quality(found) < 0.96:
                        alternatives = [
                            track
                            for track in tracks[i + 1 : limit]
                            if track[1] == ref and abs(track[2] - offset) > 1
                        ]
                        for _, _, other_offset, other_seeds in alternatives[:2]:
                            check(ref, other_offset, other_seeds, wide=True)
                    break
                continue
            if found and len(found) < 12 and len(scanned) < 4:
                scan(ref, seeds)
            elif i < 4:
                # A moving rectangle can also be ordinary motion inside an already matched video.
                # A whole-episode scan of this extra view needs repeated, high-ranking neighbours.
                repeating = {q for weight, q, _, _ in seeds if weight >= 0.25}
                if not speculative or len(repeating) >= 2:
                    pending.setdefault(ref, seeds)
            if verified and (
                i >= 6 or verified[-1][1]["preview"]["duration_s"] >= 0.8 * duration
            ):
                break
            if not verified and i == min(17, limit - 1, len(tracks) - 1):
                for ref, probes in pending.items():
                    scan(ref, probes)
                    if verified:
                        break
        if not focused and not verified and not box and duration >= 5:
            from .crop_hash import long_window_candidates

            raw = pixels(path, 0, duration)
            ranked = long_window_candidates(db, raw, windows)
            seen = set()
            for _, ref, off, seeds in ranked:
                key = (ref, round(off))
                if key in seen:
                    continue
                seen.add(key)
                row, ref_path = source(ref)
                if ref_path:
                    rr = pixels(
                        ref_path,
                        off - 1.5,
                        min(row["duration_s"], off + duration + 1.5),
                    )
                    anchors = [
                        (0.5, t, off + t, seeds[0][3])
                        for t in (duration * f for f in (0.1, 0.3, 0.5, 0.7, 0.9))
                    ]
                    pts = trace(raw, rr, off, anchors)
                    if pts and pts[-1][0] - pts[0][0] >= 0.60 * duration:
                        # The legacy trace records quarter-second frame starts.
                        h = track_hit(row, pts, anchors, duration)
                        for side in ("query", "reference"):
                            cap = duration if side == "query" else row["duration_s"]
                            h[side]["end_s"] = round(
                                min(
                                    cap,
                                    pts[-1][int(side == "reference")] + 0.25,
                                ),
                                3,
                            )
                        verified.append((_point_quality(pts), h))
                        break
                if len(seen) >= 40:
                    break
    chosen = []
    for quality, hit in sorted(verified, key=lambda item: -item[0]):
        prior = next(
            (
                h
                for h in chosen
                if h["reference_video"]["id"] == hit["reference_video"]["id"]
                and min(h["query"]["end_s"], hit["query"]["end_s"])
                - max(h["query"]["start_s"], hit["query"]["start_s"])
                > 0.6
                * min(
                    h["query"]["end_s"] - h["query"]["start_s"],
                    hit["query"]["end_s"] - hit["query"]["start_s"],
                )
            ),
            None,
        )
        if prior is None:
            chosen.append(hit)
    return chosen


def repair_short_matches(library, query, path, report):
    from collections import defaultdict
    from contextlib import closing
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .video_panels import rescue_regions

    duration = query["duration_s"]
    previous = report["hits"]
    if not 0.35 <= duration <= 20 or not report.get("visual_models"):
        return []
    strong = any(_strong_hit(h, duration) for h in previous)
    if not strong:
        width, height, layout = rescue_regions(
            path, duration, report.get("query_regions", ())
        )
        existing = defaultdict(list)
        for hit in previous[:6]:
            region = hit.get("query_region")
            box = (
                tuple(region[k] for k in ("x", "y", "width", "height"))
                if region
                else None
            )
            if box == (0, 0, width // 2 * 2, height // 2 * 2):
                box = None
            existing[box].append(hit)
        backed = [
            box
            for box, hits in existing.items()
            if box
            and any(
                any(p.get("metric") == "crop_correlation" for p in h["anchors"])
                for h in hits
            )
        ]
        proposals = list(
            dict.fromkeys(
                [(box, 0.0, duration) for box in backed]
                + layout
                + [(box, 0.0, duration) for box in existing if box]
            )
        )
        if (None, 0.0, duration) not in proposals:
            proposals.append((None, 0.0, duration))
    output = []
    with (
        closing(library.connect()) as db,
        TemporaryDirectory(prefix="visual-neighbours-") as scratch,
    ):
        assets = {}

        def source(ref):
            if ref not in assets:
                row = db.execute(
                    "SELECT id,title,episode,filename,duration_s FROM reference_video WHERE id = ?",
                    (ref,),
                ).fetchone()
                assets[ref] = (
                    (
                        row,
                        library._comparison_source(
                            ref, row["filename"], Path(scratch) / ref
                        ),
                    )
                    if row
                    else (None, None)
                )
            return assets[ref]

        def attach_region(chosen, box, width, height):
            if chosen and box:
                region = next(
                    (
                        r
                        for r in report.get("query_regions", [])
                        if tuple(r[k] for k in ("x", "y", "width", "height")) == box
                    ),
                    None,
                )
                if region is None:
                    region = dict(zip(("x", "y", "width", "height"), box)) | {
                        "id": len(report.get("query_regions", [])) + 1,
                        "frame_width": width,
                        "frame_height": height,
                    }
                    report.setdefault("query_regions", []).append(region)
                for hit in chosen:
                    hit["query_region"] = region

        if not strong:
            for box, begin, end in proposals:
                chosen = _verify_view(
                    library.vector_index,
                    db,
                    source,
                    query,
                    path,
                    report.get("job_id"),
                    box,
                    begin,
                    end,
                    existing.get(box, ()),
                    speculative=bool(previous and box and box not in existing),
                )
                attach_region(chosen, box, width, height)
                output.extend(chosen)
                if chosen and (
                    not box
                    or end - begin < duration - 0.2
                    or any(h["preview"]["duration_s"] > 0.75 * duration for h in chosen)
                ):
                    break

        from .errors import CommandError
        from .visual_layers import background_views

        try:
            background_candidates = query.get("background_candidates", set())
            candidates = [
                hit
                for hit in previous + output
                if hit["reference_video"]["id"] in background_candidates
                or "visual" in hit["kinds"]
            ]
            views = background_views(path, source, duration, candidates)
            for background, width, height, box, begin, end in views:
                # A verified secondary track already covering this view needs no extra search.
                if any(
                    h["reference_video"]["id"] != background
                    and h["score"] >= 85
                    and h["query"]["start_s"] <= begin + 0.15
                    and h["query"]["end_s"] >= end - 0.15
                    and not box
                    for h in previous + output
                ):
                    continue
                chosen = _verify_view(
                    library.vector_index,
                    db,
                    source,
                    query,
                    path,
                    report.get("job_id"),
                    box,
                    begin,
                    end,
                    (),
                    focused=True,
                )
                attach_region(chosen, box, width, height)
                output.extend(chosen)
        except (OSError, CommandError):
            logger.warning("背景核验未完成，保留已验证片段", exc_info=True)
    return output
