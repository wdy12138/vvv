"""Score cropped queries against existing frame hashes before opening a candidate video."""

from __future__ import annotations

import json
from math import log1p


class CropHashQuery:
    def __init__(self, frames):
        import cv2
        import numpy as np

        slots = sorted(frames)
        images = [frames[q] for q in slots]
        self.times = (np.asarray(slots) + 0.5) / 4
        codes, masks = [], []
        for scale in (0.34, 0.40, 0.47, 0.56, 0.67, 0.80, 0.92, 1.0):
            offsets = np.linspace(0, 1 - scale, int(np.ceil((1 - scale) / 0.07)) + 1)
            xs, ys = np.meshgrid(offsets, offsets)
            xx = ((np.arange(9) + 0.5) / 9 - xs.reshape(-1, 1)) / scale
            yy = ((np.arange(8) + 0.5) / 8 - ys.reshape(-1, 1)) / scale
            valid = ((xx[:, :-1] >= 0) & (xx[:, 1:] <= 1))[:, None, :] & (
                (yy >= 0) & (yy <= 1)
            )[:, :, None]
            # Sampling inside the unknown crop has a larger antialiasing footprint than whole-frame hashing.
            side = images[0].shape[0]
            gx = np.clip(np.rint(xx * side - 0.5).astype(int), 0, side - 1)
            gy = np.clip(np.rint(yy * side - 0.5).astype(int), 0, side - 1)
            blurred = np.stack(
                [
                    cv2.GaussianBlur(
                        f,
                        (0, 0),
                        sigmaX=side / (9 * scale) * 0.37,
                        sigmaY=side / (8 * scale) * 0.37,
                    )
                    for f in images
                ]
            )
            values = blurred[:, gy[:, :, None], gx[:, None, :]].astype(np.int16)
            delta = values[:, :, :, :-1] - values[:, :, :, 1:]
            for output, array in [
                (codes, delta > 0),
                (masks, valid[None] & (np.abs(delta) >= 3)),
            ]:
                packed = np.packbits(
                    array.reshape(len(slots), gx.shape[0], 64),
                    axis=-1,
                    bitorder="little",
                )
                output.append(packed.copy().view("<u8")[:, :, 0])
        self.codes = np.concatenate(codes, axis=1)
        self.masks = np.concatenate(masks, axis=1)
        self.references = {}

    def load(self, db, ids):
        import numpy as np

        missing = list(set(ids) - self.references.keys())
        if not missing:
            return
        self.references.update(dict.fromkeys(missing))
        placeholders = ",".join("?" for _ in missing)
        for row in db.execute(
            f"SELECT id, sampling_fps, features FROM reference_video "
            f"WHERE id IN ({placeholders}) AND frame_count <= 5000",
            missing,
        ):
            frames = json.loads(row["features"] or "{}").get("frames", [])
            valid = [
                (p["timestamp_s"], int(p["dhash64"], 16))
                for p in frames
                if p.get("dhash64")
            ]
            if valid and row["sampling_fps"]:
                times = np.array([t for t, _ in valid]) + 0.5 / row["sampling_fps"]
                hashes = np.array([v for _, v in valid], dtype=np.uint64)
                self.references[row["id"]] = times, hashes, row["sampling_fps"]

    def score(self, ref, indices, offset):
        import numpy as np

        times, hashes, fps = self.references[ref]
        target = self.times[indices] + offset
        after = np.searchsorted(times, target).clip(0, len(times) - 1)
        before = (after - 1).clip(0, len(times) - 1)
        nearest = np.where(
            abs(times[before] - target) < abs(times[after] - target), before, after
        )
        valid = abs(times[nearest] - target) <= 0.65 / fps
        if valid.sum() < 2:
            return 0.0
        indices, nearest = indices[valid], nearest[valid]
        mask = self.masks[indices]
        xor = (self.codes[indices] ^ hashes[nearest, None]) & mask
        pop = getattr(np, "bitwise_count", None)
        if pop is None:
            # Support NumPy 1.x without depending on a platform-specific popcount.
            def pop(a):
                return np.unpackbits(
                    a.copy().view(np.uint8).reshape(*a.shape, 8), axis=-1
                ).sum(axis=-1)

        n = pop(mask).sum(axis=0).astype(float)
        wrong = pop(xor).sum(axis=0)
        control = np.zeros_like(n)
        for shift in (max(4, round(4 * fps)), max(8, len(hashes) // 3)):
            other = hashes[(nearest + shift) % len(hashes), None]
            control += pop((self.codes[indices] ^ other) & mask).sum(axis=0)
        score = (0.25 * (n - 2 * wrong) + 0.75 * (control - 2 * wrong)) / np.sqrt(
            n + 12
        )
        return float(score.max())

    def rerank(self, db, tracks, shots):
        import numpy as np

        # A lone insert may be buried by episode-wide votes. Include candidates ranked within each short shot.
        pool = list(tracks[:48])
        for a, b in shots:
            within = [
                (sum(p[0] for p in t[3] if a <= p[1] < b), i)
                for i, t in enumerate(tracks)
            ]
            pool.extend(tracks[i] for w, i in sorted(within, reverse=True)[:5] if w > 0)
        distinct = {}
        for track in pool:
            distinct.setdefault((track[1], track[2]), track)
        self.load(db, [t[1] for t in distinct.values()])
        ranked = []
        all_indices = np.arange(len(self.times))[::2]
        for weight, ref, offset, seeds in distinct.values():
            if self.references.get(ref) is None:
                ranked.append((log1p(weight), ref, offset, seeds))
                continue
            center = seeds[0][1]
            shot = next(((a, b) for a, b in shots if a <= center < b), None)
            indices = (
                np.flatnonzero((self.times >= shot[0]) & (self.times < shot[1]))
                if shot
                else None
            )
            local_scores = []
            for dt in (
                round(offset * 2) / 2 - 0.5,
                round(offset * 2) / 2,
                round(offset * 2) / 2 + 0.5,
            ):
                full = self.score(ref, all_indices, dt)
                local = (
                    self.score(ref, indices, dt)
                    if indices is not None and len(indices) >= 2
                    else 0.0
                )
                # Full-length and shot-local evidence compete on their respective evidence lengths.
                local_scores.append(
                    (max(0.85 * (full - 4), 0.8 * (local - 2.5) if local else -4.0), dt)
                )
            value, dt = max(local_scores)
            ranked.append((value + log1p(weight), ref, dt, seeds))
        return sorted(ranked, key=lambda t: -t[0])


def long_window_candidates(db, frames, windows):
    """Check temporal hypotheses against the already stored frame hashes in batches."""
    import numpy as np

    if not hasattr(np, "bitwise_count") or len(frames) < 12:
        return []
    matcher = CropHashQuery(frames)
    distinct = {}
    for track in windows:
        _, ref, offset, _ = track
        key = ref, round(offset * 2) / 2
        if key not in distinct:
            distinct[key] = track
        if len(distinct) >= 5000:
            break
    ids = list(dict.fromkeys(ref for ref, offset in distinct))
    for start in range(0, len(ids), 80):
        matcher.load(db, ids[start : start + 80])
    tracks = [t for t in distinct.values() if matcher.references.get(t[1]) is not None]
    tracks = [
        (w, ref, dt + shift, seeds)
        for w, ref, dt, seeds in tracks
        for shift in (-0.5, 0.0, 0.5)
    ]
    ranked = []
    for start in range(0, len(tracks), 48):
        group = tracks[start : start + 48]
        hashes, controls, valid = [], [], []
        for _, ref, offset, _ in group:
            ts, hs, fps = matcher.references[ref]
            target = matcher.times + round(offset * 2) / 2
            above = np.searchsorted(ts, target).clip(0, len(ts) - 1)
            below = (above - 1).clip(0, len(ts) - 1)
            nearest = np.where(
                abs(ts[below] - target) < abs(ts[above] - target), below, above
            )
            valid.append(abs(ts[nearest] - target) <= 0.8 / fps)
            hashes.append(hs[nearest])
            controls.append(hs[(nearest + max(4, len(hs) // 3)) % len(hs)])
        mask = matcher.masks[None, :, :] * np.asarray(valid)[:, :, None]
        n = np.bitwise_count(mask).sum(axis=1).astype(float)
        err = np.bitwise_count(
            (matcher.codes[None, :, :] ^ np.asarray(hashes)[:, :, None]) & mask
        ).sum(axis=1)
        control = np.bitwise_count(
            (matcher.codes[None, :, :] ^ np.asarray(controls)[:, :, None]) & mask
        ).sum(axis=1)
        scores = ((0.45 * n + 1.1 * control - 2 * err) / np.sqrt(n + 8)).max(axis=1)
        ranked.extend(
            (float(score) + 0.5 * log1p(weight), ref, round(offset * 2) / 2, seeds)
            for score, (weight, ref, offset, seeds) in zip(scores, group)
        )
    return sorted(ranked, reverse=True)
