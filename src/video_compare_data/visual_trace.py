"""Verify a short temporal hypothesis against original pixels, including spatial crops."""

from __future__ import annotations

import itertools
from collections import defaultdict
from math import ceil, floor
from statistics import median

from .config import AnalysisConfig
from .errors import CommandError
from .utils import run_command

STEP = 0.25
SIZE = 64


def hypotheses(candidates):
    # Two staggered bins tolerate reference frames sampled on opposite sides of a second.
    tracks = []
    for ref, routes in candidates.items():
        bins = defaultdict(dict)
        for kind in ("sscd", "isc21"):
            for point in routes.get(kind + "_vote", ()):
                q, r = point["query_s"], point["reference_s"]
                weight = (0.08 + max(0.05, point["similarity"]) ** 1.3) / (
                    point.get("rank", 1) ** 0.55
                )
                view = kind, point.get("view", "original")
                for shift in (0.0, 0.5):
                    bucket = bins[shift, floor((r - q) / 1.5 + shift)]
                    votes = bucket.setdefault(q, {})
                    if view not in votes or votes[view][0] < weight:
                        votes[view] = (weight, q, r, kind)
        options = []
        for bucket in bins.values():
            points = []
            for votes in bucket.values():
                ordered = sorted(votes.values(), reverse=True)
                weight, q, r, kind = ordered[0]
                weight += 0.7 * sum(p[0] for p in ordered[1:3])
                points.append((weight, q, r, kind))
            score = sum(p[0] for p in points) * min(
                1.0, len({p[2] for p in points}) / len(points) + 0.25
            )
            options.append((score, sorted(points, reverse=True)))
        chosen = []
        for score, points in sorted(options, reverse=True):
            offset = median(p[2] - p[1] for p in points)
            if any(abs(offset - earlier) < 1.25 for earlier in chosen):
                continue
            chosen.append(offset)
            tracks.append((score, ref, offset, points))
            if len(chosen) == 3:
                break
    return sorted(tracks, key=lambda track: -track[0])


def corroborated_window(candidates, duration, fps):
    """Both learned routes must support the same unit-rate offset up to both ends."""
    for routes in candidates.values():
        if any(p.get("complete_crosscheck") for p in routes.get("isc21_vote", ())):
            return True
        if not (routes.get("sscd") and routes.get("isc21")):
            continue
        offsets = defaultdict(lambda: defaultdict(set))
        for kind in ("sscd", "isc21"):
            for p in routes[kind]:
                step = p.get("sample_stride", 1) / fps
                q = p["query_s"]
                for shift in (0.0, 0.5):
                    bucket = (
                        shift,
                        floor((p["reference_s"] - q) / max(step, 0.25) + shift),
                    )
                    offsets[bucket][kind].add(q)
        for evidence in offsets.values():
            common = evidence["sscd"] & evidence["isc21"]
            if (
                len(common) >= max(4, ceil(0.65 * duration / step))
                and min(common) <= 0.5 * step
                and max(common) + step >= duration - 0.25
            ):
                return True
    return False


def pixels(path, begin, end, *, fps=4):
    import numpy as np

    # Reference clips can be VFR. Seek and resample on presentation timestamps.
    first = max(0, floor(begin * fps))
    count = ceil(end * fps) - first
    if count <= 0:
        return {}
    result = run_command(
        [
            AnalysisConfig.from_env().ffmpeg_command,
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-threads",
            "1",
            "-ss",
            str(first / fps),
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps={fps},scale={SIZE}:{SIZE}:flags=area,format=gray",
            "-frames:v",
            str(count),
            "-threads:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        timeout_s=12,
        text=False,
    )
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, SIZE, SIZE)
    return dict(enumerate(frames, first))


def _spatial_fit(query, reference, region=None):
    import cv2

    def fit(size):
        pattern = cv2.resize(query, (size, size), interpolation=cv2.INTER_AREA)
        search = reference
        if region:
            x0, y0, x1, y1 = (round(n * size) for n in region)
            pattern = pattern[y0:y1, x0:x1]
            search = reference[y0 : SIZE - size + y1, x0 : SIZE - size + x1]
        if cv2.meanStdDev(pattern)[1].max() < 5:
            return 0.0, (0, 0, size)
        surface = cv2.matchTemplate(search, pattern, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(surface)
        return score, (x, y, size)

    coarse = (64, 57, 51, 45, 40, 35, 31, 27, 24, 21, 18, 15)
    score, box = max(fit(size) for size in coarse)
    if 0.65 < score < 0.985:
        neighbors = [
            n
            for n in range(max(14, box[2] - 3), min(SIZE, box[2] + 3) + 1)
            if n not in coarse
        ]
        return max([(score, box)] + [fit(n) for n in neighbors])
    return score, box


def _normalized(crop, region=None):
    import cv2
    import numpy as np

    if region:
        h, w = crop.shape[:2]
        x0, y0, x1, y1 = region
        crop = crop[round(y0 * h) : round(y1 * h), round(x0 * w) : round(x1 * w)]
    gray = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    detail = gray - cv2.GaussianBlur(gray, (5, 5), 1.2)
    gray -= gray.mean()
    if gray.std() < 4 or detail.std() < 0.9:
        return np.zeros(gray.size * 2, dtype=np.float32)
    return np.concatenate(
        (
            gray.ravel() * (0.6**0.5 / max(1.0, np.linalg.norm(gray))),
            detail.ravel() * (0.4**0.5 / max(1.0, np.linalg.norm(detail))),
        )
    )


def trace(query, reference, offset, seeds, region=None):
    import numpy as np

    # Estimate one crop and one time offset per shot. A repeatable transform over multiple
    # frames distinguishes a true crop from an isolated high-scoring image patch.
    predicted = round(offset / STEP)
    fits = []
    locations = list(
        dict.fromkeys(round(p[1] / STEP) for p in seeds if round(p[1] / STEP) in query)
    )
    if not locations:
        return []
    samples = locations[:4]
    # A common crop across several times is more discriminative than the strongest
    # individual correlation, particularly in low-texture close-ups.
    for shift in (0, 1, -1):
        qs = list(dict.fromkeys(q + shift for q in samples if q + shift in query))
        if not qs:
            continue
        for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4):
            dt = predicted + delta
            valid = [q for q in qs if q + dt in reference]
            if not valid:
                continue
            if len(valid) == 1:
                q = valid[0]
                left, right = query[q], reference[q + dt]
            else:
                left = np.stack([query[q] for q in valid], axis=-1)
                right = np.stack([reference[q + dt] for q in valid], axis=-1)
            score, box = _spatial_fit(left, right, region)
            if score >= 0.56:
                fits.append((score, box, dt))
        if fits and max(f[0] for f in fits) >= 0.91:
            break
    if not fits or max(f[0] for f in fits) < 0.82:
        for q in samples[:3]:
            for dt in range(predicted - 3, predicted + 4):
                if q + dt in reference:
                    score, box = _spatial_fit(query[q], reference[q + dt], region)
                    if score >= 0.75:
                        fits.append((score * 0.9, box, dt))
    if not fits:
        return []
    qslots = sorted(query)
    qvec = np.stack([_normalized(query[q], region) for q in qslots])
    found = []
    tried = set()
    for _, box, time_offset in sorted(fits, reverse=True):
        if box in tried:
            continue
        tried.add(box)
        x, y, size = box
        rvec = {
            r: _normalized(frame[y : y + size, x : x + size], region)
            for r, frame in reference.items()
        }
        offsets = range(predicted - 5, predicted + 6)
        similarity = {}
        for dt in range(offsets.start - 1, offsets.stop + 1):
            similarity[dt] = {
                q: float(qvec[i] @ rvec[q + dt])
                for i, q in enumerate(qslots)
                if q + dt in rvec
            }
        for dt in offsets:
            groups = []
            evidence = {}
            for q, direct in similarity[dt].items():
                sim = max(
                    direct,
                    similarity[dt - 1].get(q, 0.0) - 0.07,
                    similarity[dt + 1].get(q, 0.0) - 0.07,
                )
                evidence[q] = sim
                if sim < 0.58:
                    continue
                if groups:
                    last = groups[-1][-1][0]
                    gap = q - last
                    continuous = gap <= 3 or (
                        gap <= 9
                        and min(evidence.get(i, 0.0) for i in range(last, q)) >= 0.32
                    )
                if not groups or not continuous:
                    groups.append([])
                groups[-1].append((q, sim))
            for group in groups:
                if (
                    len(group) < 2
                    or max(s for _, s in group) < 0.84
                    or median(s for _, s in group) < 0.73
                ):
                    continue
                if len(group) == 2 and (
                    group[-1][0] != group[0][0] + 1 or min(s for _, s in group) < 0.84
                ):
                    continue
                # A pair of isolated frames cannot establish continuity across a shot change.
                if len(group) < 0.60 * (group[-1][0] - group[0][0] + 1):
                    continue
                found.append((sum(s for _, s in group), dt, group))
        if found and max(len(row[2]) for row in found) >= len(query) - 1:
            break
        if len(tried) == 6:
            break
    if not found:
        return []
    # All offsets here describe the same coarse hypothesis. Prefer continuous pixel support.
    _, dt, group = max(found, key=lambda row: row[0])
    return [(q * STEP, (q + dt) * STEP, sim) for q, sim in group]


def _short_shots(frames):
    import numpy as np

    slots = sorted(frames)
    if len(slots) < 4:
        return []
    cuts = [slots[0]]
    for prev, cur in itertools.pairwise(slots):
        left = frames[prev].astype(np.float32)
        right = frames[cur].astype(np.float32)
        distance = float(np.abs(left - right).mean())
        if distance < 26:
            continue
        left -= left.mean()
        right -= right.mean()
        corr = float(
            np.sum(left * right)
            / max(1.0, np.linalg.norm(left) * np.linalg.norm(right))
        )
        if corr < 0.53:
            cuts.append(cur)
    cuts.append(slots[-1] + 1)
    return [
        (a * STEP, b * STEP) for a, b in itertools.pairwise(cuts) if 1 <= b - a <= 10
    ]


def verify_tracks(
    library,
    db,
    query_path,
    scratch,
    candidates,
    duration,
    *,
    previous=(),
    budget=8,
    query_frames=None,
    region=None,
):
    tracks = hypotheses(candidates)
    if not tracks:
        return []
    query = pixels(query_path, 0, duration) if query_frames is None else query_frames
    if not query:
        return []
    hits = []
    covered = [(h["query"]["start_s"], h["query"]["end_s"]) for h in previous]
    # Give a brief independent shot a vote even when longer neighbouring shots
    # have many more matching frames. All candidates still require pixel verification.
    if budget >= 8:
        from .crop_hash import CropHashQuery

        shots = _short_shots(query)
        reranked = CropHashQuery(query).rerank(db, tracks, shots)
        reserved = []
        for begin, end in shots:
            if any(a <= begin and end <= b for a, b in covered):
                continue
            ranked = []
            for index, (_, ref, offset, seeds) in enumerate(tracks):
                evidence = [p for p in seeds if begin <= p[1] < end]
                if evidence:
                    ranked.append(
                        (sum(p[0] for p in evidence), index, (ref, offset, evidence))
                    )
            if ranked:
                weight, index, (ref, offset, evidence) = max(
                    ranked, key=lambda r: r[:1]
                )
                reserved.append((weight, ref, offset, evidence))
        tracks = (
            tracks[:2]
            + sorted(reserved, key=lambda t: -t[0])[:3]
            + reranked[:5]
            + tracks[2:]
        )
    attempted_windows = set()
    tried_slots = defaultdict(int)
    attempted = 0
    for _, ref, offset, seeds in tracks:
        if attempted >= budget:
            break
        if (ref, offset) in attempted_windows:
            continue
        seeds = [
            p
            for p in seeds
            if tried_slots[floor(p[1] * 2)] < 4
            and not any(a <= p[1] + 0.10 < b for a, b in covered)
        ]
        if not seeds:
            continue
        uncovered = {floor(p[1] * 2) for p in seeds}
        if seeds[0][0] < 0.10 and len(seeds) < 2:
            continue
        for slot in uncovered:
            tried_slots[slot] += 1
        attempted += 1
        attempted_windows.add((ref, offset))
        row = db.execute(
            "SELECT id, title, episode, filename, duration_s FROM reference_video WHERE id = ?",
            (ref,),
        ).fetchone()
        if row is None:
            continue
        try:
            path = library._comparison_source(ref, row["filename"], scratch / ref)
            if path is None:
                continue
            lo, hi = min(p[1] for p in seeds), max(p[1] for p in seeds)
            begin, end = (
                (max(0.0, lo - 0.8), min(duration, hi + 1.0))
                if hi - lo < 2
                else (0.0, duration)
            )
            subset = {q: f for q, f in query.items() if begin <= (q + 0.5) * STEP < end}
            reference = pixels(
                path, offset + begin - 1.5, min(row["duration_s"], offset + end + 1.5)
            )
            points = trace(subset, reference, offset, seeds, region)
            if points and (
                (begin > 0 and points[0][0] < begin + 0.5)
                or (end < duration and points[-1][0] > end - 0.6)
            ):
                reference = pixels(
                    path, offset - 1.5, min(row["duration_s"], offset + duration + 1.5)
                )
                points = trace(query, reference, offset, seeds, region) or points
        except (OSError, CommandError):
            continue
        if points:
            q0, r0, _ = points[0]
            q1 = min(duration, points[-1][0] + STEP)
            r1 = min(row["duration_s"], points[-1][1] + STEP)
            preview_frames = floor(min(q1 - q0, r1 - r0) * 25 + 1e-7)
            routes = list(dict.fromkeys(p[3] for p in seeds))
            score = min(
                98,
                round(74 + 17 * median(p[2] for p in points) + min(7, len(points) / 3)),
            )
            hits.append(
                {
                    "query": {"start_s": q0, "end_s": round(q1, 3)},
                    "reference": {"start_s": r0, "end_s": round(r1, 3)},
                    "reference_video": {k: row[k] for k in ("id", "title", "episode")},
                    "anchors": [
                        {
                            "query_s": q,
                            "reference_s": r,
                            "distance": round(1 - sim, 4),
                            "metric": "crop_correlation",
                            "mirrored": False,
                        }
                        for q, r, sim in points[:30]
                    ],
                    "anchor_count": len(points),
                    "kinds": routes,
                    "reference_rate": 1.0,
                    "score": score,
                    "pairs": [],
                    "preview": {
                        "duration_s": preview_frames / 25,
                        "frame_count": preview_frames,
                        "fps": 25,
                    },
                }
            )
            covered.append((q0, q1))
        if attempted >= budget or any(
            a <= STEP and b >= duration - STEP for a, b in covered
        ):
            break
    return hits


def panel_support(candidates):
    """Decide whether another expensive pass has a plausible panel/timeline to verify."""
    for routes in candidates.values():
        buckets = defaultdict(set)
        for kind in ("sscd", "isc21"):
            for p in routes.get(kind + "_vote", ()):
                if p.get("rank", 1) > 6:
                    continue
                sim = p["similarity"]
                if p.get("rank", 1) == 1 and sim >= (0.53 if kind == "sscd" else 0.67):
                    return True
                q = p["query_s"]
                r = p["reference_s"]
                for phase in (0.0, 0.5):
                    times = buckets[phase, floor((r - q) / 1.5 + phase)]
                    times.add(round(q * 2))
                    if len(times) >= 3 and max(times) - min(times) >= 3:
                        return True
    return False
