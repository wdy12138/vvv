"""Refine the reference clock of already verified short copies using their motion."""

from __future__ import annotations

import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from .errors import CommandError
from .visual_rescue import _keypoints, _registration, sampled_images

FPS = 24


def _transforms(query, reference, offset):
    import cv2
    import numpy as np

    slots = sorted(query)
    fits = []
    descriptions = {}
    for pos in np.linspace(0, len(slots) - 1, 4, dtype=int):
        q = slots[pos]
        query_features = _keypoints(query[q])
        for shift in (0, -0.25, 0.25, -0.58, 0.58):
            r = round(q + (offset + shift) * FPS)
            if r in reference:
                if r not in descriptions:
                    descriptions[r] = _keypoints(reference[r])
                match = _registration(query_features, descriptions[r])
                if match:
                    fits.append(match)
    if fits:
        return fits

    # A tight crop can contain too few corners for an affine fit.
    for q in (slots[len(slots) // 3], slots[2 * len(slots) // 3]):
        for size in (48, 40, 34, 29, 24, 20, 17, 14, 12):
            template = cv2.resize(query[q], (size, size), interpolation=cv2.INTER_AREA)
            if template.std() < 6:
                continue
            for r in range(
                round(q + (offset - 0.65) * FPS),
                round(q + (offset + 0.65) * FPS) + 1,
                5,
            ):
                if r not in reference:
                    continue
                image = cv2.resize(reference[r], (48, 48), interpolation=cv2.INTER_AREA)
                surface = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(surface)
                if score > 0.65:
                    fits.append((score, (size / 48, x * 3, size / 48, y * 3)))
    return fits


def _blocks(images):
    import cv2
    import numpy as np

    values = np.stack(
        [cv2.resize(f, (24, 24), interpolation=cv2.INTER_AREA) for f in images]
    )
    return (
        values.astype(np.float32)
        .reshape(-1, 3, 8, 3, 8)
        .transpose(0, 1, 3, 2, 4)
        .reshape(-1, 9, 64)
    )


def _clock_cost(query, reference, positions):
    import numpy as np

    def spatial_error(diff):
        # Cropped subtitles or a compositing edge should not dominate whole-frame timing.
        return np.sort(abs(diff).mean(axis=-1), axis=-1)[:, :, 1:7].mean(axis=-1)

    def temporal_mean(errors):
        return np.sort(errors, axis=1)[:, : math.ceil(errors.shape[1] * 0.85)].mean(
            axis=1
        )

    aligned = reference[positions]
    per_frame = spatial_error(aligned - query)
    cost = temporal_mean(per_frame)
    for lag in (2, 4):
        difference = (aligned[:, lag:] - aligned[:, :-lag]) - (
            query[lag:] - query[:-lag]
        )
        cost += 0.8 * temporal_mean(spatial_error(np.clip(difference, -35, 35)))
    return cost, per_frame


def _refine_clock(path, box, ref_path, duration, start, stop, offset):
    import cv2
    import numpy as np

    query = sampled_images(path, start, stop, FPS, box=box, side=144)
    reference = sampled_images(
        ref_path,
        max(0, start + offset - 1.1),
        min(duration, stop + offset + 1.1),
        FPS,
        side=144,
    )
    if len(query) < 6 or len(reference) < len(query):
        return None
    qs, rs = np.array(sorted(query)), np.array(sorted(reference))
    low = max(rs[0] - qs[0], math.floor((offset - 0.8) * FPS), math.ceil(-start * FPS))
    high = min(
        rs[-1] - qs[-1],
        math.ceil((offset + 0.8) * FPS),
        math.floor((duration - stop) * FPS),
    )
    if low >= high:
        return None
    shifts = np.arange(low, high + 1)
    before = int(np.argmin(abs(shifts / FPS - offset)))
    positions = qs[None, :] + shifts[:, None] - rs[0]
    qb = _blocks(query[q] for q in qs)
    fits = _transforms(query, reference, offset)
    seen = set()
    best = None
    for _, (sx, dx, sy, dy) in sorted(fits, reverse=True):
        key = round(sx * 48), round(dx / 3), round(sy * 48), round(dy / 3)
        if key in seen:
            continue
        seen.add(key)
        # 144px input to a 48px verification grid, aligned on pixel centres.
        warp = np.float32([[3 * sx, 0, dx + sx], [0, 3 * sy, dy + sy]])
        rb = _blocks(
            cv2.warpAffine(
                reference[r],
                warp,
                (48, 48),
                flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            for r in rs
        )
        costs, errors = _clock_cost(qb, rb, positions)
        after = int(np.argmin(costs))
        if best is None or costs[after] < best[0]:
            gain = costs[before] - costs[after]
            noise = max(0.5, float(np.median(abs(np.diff(costs)))))
            halves = np.array_split(errors[before] - errors[after], 2)
            supported = (
                gain > noise
                and np.median(costs) - costs[after] > 2 * noise
                and all(float(np.median(part)) >= -noise for part in halves)
            )
            best = (costs[after], float(shifts[after] / FPS) if supported else None)
        if len(seen) == 3:
            break
    return best[1] if best else None


def refine_short_clocks(library, path, hits):
    selected = []
    for hit in hits[:4]:
        q, r = hit["query"], hit["reference"]
        span = q["end_s"] - q["start_s"]
        if (
            0.3 <= span <= 2.6
            and abs(span - (r["end_s"] - r["start_s"])) <= 0.2
            and abs(hit.get("reference_rate", 1.0) - 1.0) < 0.025
            and "identical" not in hit["kinds"]
        ):
            selected.append(hit)
    if not selected:
        return
    with (
        closing(library.connect()) as db,
        TemporaryDirectory(prefix="visual-clock-") as scratch,
    ):
        for hit in selected:
            ref = hit["reference_video"]["id"]
            row = db.execute(
                "SELECT filename, duration_s FROM reference_video WHERE id = ?", (ref,)
            ).fetchone()
            if row is None:
                continue
            region = hit.get("query_region")
            box = (
                tuple(region[k] for k in ("x", "y", "width", "height"))
                if region
                else None
            )
            q, r = hit["query"], hit["reference"]
            try:
                ref_path = library._comparison_source(
                    ref, row["filename"], Path(scratch) / ref
                )
                if ref_path is None:
                    continue
                delta = _refine_clock(
                    path,
                    box,
                    ref_path,
                    row["duration_s"],
                    q["start_s"],
                    q["end_s"],
                    r["start_s"] - q["start_s"],
                )
            except (OSError, CommandError):
                continue
            if delta is not None:
                # Keep the original recall anchors at the timestamps where they were measured.
                hit["reference"] = r | {
                    "start_s": round(q["start_s"] + delta, 3),
                    "end_s": round(q["end_s"] + delta, 3),
                }
                count = math.floor((q["end_s"] - q["start_s"]) * 25 + 1e-7)
                hit["preview"] = {
                    "duration_s": count / 25,
                    "frame_count": count,
                    "fps": 25,
                }
