from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import ceil
from pathlib import Path

from .visual_geometry import open_video


@dataclass(frozen=True)
class VideoPanels:
    width: int
    height: int
    regions: list[tuple[int, int, int, int]]


def detect_video_panels(path: Path, duration_s: float) -> VideoPanels | None:
    import cv2
    import numpy as np

    if duration_s < 1:
        return None
    samples = []
    count = 32 if duration_s <= 20 else 12
    targets = np.linspace(0.015, 0.985, count) * duration_s
    with open_video(path) as capture:
        for seconds in targets:
            if duration_s <= 20:
                while capture.grab():
                    if capture.get(cv2.CAP_PROP_POS_MSEC) >= seconds * 1000:
                        break
                else:
                    break
                ok, frame = capture.retrieve()
            else:
                capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
                ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            factor = min(1.0, 400 / max(height, width))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if factor < 1:
                gray = cv2.resize(
                    gray,
                    (round(width * factor), round(height * factor)),
                    interpolation=cv2.INTER_AREA,
                )
            samples.append(gray)
    if len(samples) < 6 or len({frame.shape for frame in samples}) != 1:
        return None
    gray = np.stack(samples)
    regions = _fixed_regions(gray >= 17)
    if duration_s <= 20:
        inferred = _matte_regions(gray)
        if len(regions) < 2:
            compact = _matte_regions(gray, prefer_fewer=True)
            if len(compact) == 2 and len(inferred) != 2:
                inferred = compact
        if len(inferred) > len(regions) or (inferred and len(regions) < 2):
            regions = inferred
        if len(regions) < 2:
            seam = _borderless_split(gray)
            if seam:
                regions = seam
    if not regions and duration_s <= 20:
        inset = _inset_region(gray)
        if inset:
            regions = [(0, 0, gray.shape[2], gray.shape[1]), inset]
    if not regions:
        return None
    sample_height, sample_width = samples[0].shape
    rectangles = []
    for x, y, w, h in regions:
        left, top = round(x * width / sample_width), round(y * height / sample_height)
        right, bottom = (
            round((x + w) * width / sample_width),
            round((y + h) * height / sample_height),
        )
        crop_width, crop_height = (right - left) // 2 * 2, (bottom - top) // 2 * 2
        if min(crop_width, crop_height) < 32:
            return None
        rectangles.append((left, top, crop_width, crop_height))
    return VideoPanels(width, height, rectangles)


def _borderless_split(gray):
    """A join has a stationary edge across the canvas despite independent motion."""
    import numpy as np

    height, width = gray.shape[1:]
    best = None
    for vertical, frames in ((True, gray), (False, gray.transpose(0, 2, 1))):
        length = frames.shape[2]
        margin = max(8, round(0.15 * length))
        if length <= 2 * margin:
            continue
        diff = abs(np.diff(frames[::2].astype(np.int16), axis=2))
        strength = np.minimum(diff, 48).mean(axis=(0, 1))
        i = margin + int(strength[margin:-margin].argmax())
        nearby = np.r_[strength[i - 7 : i - 2], strength[i + 3 : i + 8]]
        if strength[i] < max(18, 3 * np.median(nearby)):
            continue
        edge = diff[:, :, i]
        if np.mean((edge > 10).mean(axis=1) > 0.52) < 0.75:
            continue
        split = i + 1
        # Static borders and a fixed edge in a moving shot should not split the image.
        changes = []
        for pane in (frames[:, ::4, :split:4], frames[:, ::4, split::4]):
            motion = abs(np.diff(pane.astype(np.int16), axis=0)).mean(axis=(1, 2))
            changes.append(motion)
        left, right = changes
        if min(left.mean(), right.mean()) < 1.2:
            continue
        if max(left.mean(), right.mean()) < 4 and min(left.max(), right.max()) < 24:
            continue
        if not np.any(np.maximum(left, right) > 2 * np.minimum(left, right) + 5):
            continue
        if best is None or strength[i] > best[0]:
            best = strength[i], vertical, split
    if best is None:
        return None
    _, vertical, cut = best
    if vertical:
        return [(0, 0, cut, height), (cut, 0, width - cut, height)]
    return [(0, 0, width, cut), (0, cut, width, height - cut)]


def _fixed_regions(samples):
    import cv2
    import numpy as np

    count, height, width = samples.shape
    stable = np.count_nonzero(samples, axis=0) >= ceil(count * 0.25)
    kernel_size = max(3, int(min(width, height) * 0.012)) | 1
    filled = cv2.morphologyEx(
        stable.astype(np.uint8),
        cv2.MORPH_CLOSE,
        np.ones((kernel_size, kernel_size), np.uint8),
    )
    _, _, components, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    regions = []
    for x, y, w, h, area in components[1:]:
        if (
            w < width * 0.12
            or h < height * 0.10
            or w * h < width * height * 0.04
            or area < w * h * 0.68
        ):
            continue
        regions.append(tuple(map(int, (x, y, w, h))))
    if not 2 <= len(regions) <= 8:
        return []

    simultaneous = np.ones(count, dtype=bool)
    for i, (x, y, w, h) in enumerate(regions):
        crop = samples[:, y : y + h, x : x + w]
        simultaneous &= crop.mean(axis=(1, 2)) >= 0.18
        # Stable, mostly dark gutters distinguish separate panels from brightness changes within a shot.
        gutters = [
            stable[y : y + h, x - 2 : x] if x >= 2 else None,
            stable[y : y + h, x + w : x + w + 2] if x + w <= width - 2 else None,
            stable[y - 2 : y, x : x + w] if y >= 2 else None,
            stable[y + h : y + h + 2, x : x + w] if y + h <= height - 2 else None,
        ]
        if sum(gutter is None or gutter.mean() <= 0.18 for gutter in gutters) < 3:
            return []
        for ox, oy, ow, oh in regions[:i]:
            if x < ox + ow and ox < x + w and y < oy + oh and oy < y + h:
                return []
    if simultaneous.sum() < ceil(count * 0.75):
        return []
    return sorted(regions, key=lambda region: (region[1], region[0]))


def _active_rect(mask):
    import numpy as np

    ys = np.flatnonzero(mask.mean(axis=1) > 0.08)
    xs = np.flatnonzero(mask.mean(axis=0) > 0.08)
    if not len(xs) or not len(ys):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1] + 1), int(ys[-1] + 1)


def _matte_regions(gray, *, prefer_fewer=False):
    import cv2
    import numpy as np

    height, width = gray.shape[1:]
    size = 144
    frames = np.stack(
        [cv2.resize(f, (size, size), interpolation=cv2.INTER_AREA) for f in gray]
    )
    mask = frames.max(axis=0) >= 16
    if mask.mean() > 0.985:
        return []

    def evidence(images):
        diff = np.abs(
            images.astype(np.int16)[:, :, 2:] - images[:, :, :-2].astype(np.int16)
        )
        return np.pad(np.median(diff, axis=0), ((0, 0), (1, 1)))

    vertical = evidence(frames)
    horizontal = evidence(frames.transpose(0, 2, 1)).T

    def partition(x, y, r, b, depth):
        active = _active_rect(mask[y:b, x:r])
        if active is None:
            return [], 0.0
        x, y, r, b = x + active[0], y + active[1], x + active[2], y + active[3]
        single = [(x, y, r, b)]
        if depth == 2:
            return single, 0.0
        best = (0.0, single)
        for axis, (lo, hi) in enumerate(((x, r), (y, b))):
            pixels = mask[y:b, x:r] if axis == 0 else mask[y:b, x:r].T
            edge = vertical[y:b, x:r] if axis == 0 else horizontal[y:b, x:r].T
            mass = pixels.mean(axis=0)
            choices = []
            for cut in range(
                max(4, round((hi - lo) * 0.17)),
                min(hi - lo - 3, round((hi - lo) * 0.83)),
            ):
                shared = pixels[:, cut - 2] & pixels[:, cut + 1]
                if shared.any():
                    band = edge[:, cut - 1 : cut + 1].max(axis=1)[shared]
                    strength = np.mean(band > 15)
                else:
                    strength = 1.0
                gutter = min(mass[cut - 1], mass[cut]) < 0.06
                jump = abs(mass[cut - 2 : cut].mean() - mass[cut : cut + 2].mean())
                if (
                    not gutter
                    and strength < 0.65
                    and not (prefer_fewer and jump >= 0.15)
                ):
                    continue
                choices.append((strength + 0.65 * jump + 0.4 * gutter, cut + lo))
            selected = []
            for score, cut in sorted(choices, reverse=True):
                if any(abs(cut - k) <= 4 for k in selected):
                    continue
                selected.append(cut)
                ranges = (
                    ((x, y, cut, b), (cut, y, r, b))
                    if axis == 0
                    else ((x, y, r, cut), (x, cut, r, b))
                )
                children = []
                bonus = 0.0
                for rect in ranges:
                    parts, value = partition(*rect, depth + 1)
                    children.extend(parts)
                    bonus += value
                if len(children) >= 2:
                    area = sum((z - u) * (v - t) for u, t, z, v in children)
                    gain = (r - x) * (b - y) - area
                    reward = (
                        gain
                        - (len(children) - 1) * size * 0.85
                        + (score - 1) * size * 0.2
                        if prefer_fewer
                        else gain + bonus * 0.05 + (score - 1) * size
                    )
                    if reward > best[0] and (gain > size or score > 1.05):
                        best = reward, children
                if len(selected) >= (4 if prefer_fewer else 2):
                    break
        return best[1], best[0]

    regions, _ = partition(0, 0, size, size, 0)
    if len(regions) < 2 or any(
        (r - x) * (b - y) < 0.02 * size * size for x, y, r, b in regions
    ):
        return []
    return [
        (
            round(x * width / size),
            round(y * height / size),
            round((r - x) * width / size),
            round((b - y) * height / size),
        )
        for x, y, r, b in regions
    ]


def _inset_region(gray):
    import cv2
    import numpy as np

    # Search for four straight borders agreeing on the same rectangle across frames.
    # Accumulating evidence in short groups also detects overlays present for a fraction of the clip.
    def edges(frames):
        diff = np.abs(
            np.diff(
                frames.astype(np.int16),
                axis=2,
                prepend=frames[:, :, :1].astype(np.int16),
            )
        )
        mag = np.minimum(diff, 55).astype(np.float32)
        return mag

    side = 112
    small = np.stack(
        [
            cv2.resize(frame, (side, side), interpolation=cv2.INTER_AREA)
            for frame in gray
        ]
    )
    vx, hy = edges(small), edges(small.transpose(0, 2, 1))
    best = None
    windows = [(0, len(gray))] + [
        (i, min(i + 2, len(gray))) for i in range(len(gray) - 1)
    ]

    def profiles(arr):
        g = arr.mean(axis=0)
        narrow = cv2.blur(g, (5, 1))
        g = np.clip((g - 0.7 * narrow) / (8 + 0.35 * narrow), 0, 3)
        along = cv2.blur(g, (1, 15))
        strength = np.max(along, axis=0)
        peaks = np.flatnonzero(
            (strength == cv2.dilate(strength[None, :], np.ones((1, 5), np.uint8))[0])
            & (strength > 0.75)
        )
        peaks = np.sort(
            sorted(
                (int(i) for i in peaks if 1 <= i < side - 1), key=lambda i: -strength[i]
            )[:20]
        )
        pairs = [
            (i, j) for i in peaks for j in peaks if side * 0.12 <= j - i <= side * 0.65
        ]
        return np.pad(np.cumsum(g, axis=0), ((1, 0), (0, 0))), np.asarray(
            pairs, dtype=int
        ).reshape(-1, 2)

    for start, end in windows:
        xgrad, xp = profiles(vx[start:end])
        ygrad, yp = profiles(hy[start:end])
        if not len(xp) or not len(yp):
            continue
        x0, x1 = xp[:, 0, None], xp[:, 1, None]
        y0, y1 = yp[:, 0], yp[:, 1]
        lines = np.stack(
            [(xgrad[y1, x] - xgrad[y0, x]) / (y1 - y0) for x in (x0, x1)]
            + [(ygrad[x1, y] - ygrad[x0, y]) / (x1 - x0) for y in (y0, y1)]
        )
        horizontal_margin = np.minimum(x0, side - x1) / side
        vertical_margin = np.minimum(y0, side - y1) / side
        weights = lines.min(axis=0) * 0.7 + lines.mean(axis=0) * 0.3
        # Insets often share an outer margin with the canvas. Require particularly
        # strong evidence for interior rectangles such as windows in a photographed room.
        weights /= 1 + 2 * np.maximum(horizontal_margin, vertical_margin)
        weights *= 1.35 if end - start == len(gray) else 1.0
        i, j = np.unravel_index(weights.argmax(), weights.shape)
        score = weights[i, j]
        if lines[:, i, j].min() < 0.65 or score < 1.03:
            continue
        if best is None or score > best[0]:
            best = score, (xp[i, 0], yp[j, 0], xp[i, 1], yp[j, 1])
    if best is None:
        return None
    h, w = gray.shape[1:]
    x, y, r, b = best[1]
    return (
        round(x * w / side),
        round(y * h / side),
        round((r - x) * w / side),
        round((b - y) * h / side),
    )


def _transient_regions(frames, fps):
    import cv2
    import numpy as np

    h, w = frames.shape[1:]
    options = []
    for i, (before, after) in enumerate(pairwise(frames), 1):
        diff = cv2.absdiff(before, after)
        if diff.max() < 24:
            continue
        smooth = cv2.GaussianBlur(diff, (3, 3), 0.65)
        background = np.median(diff)
        for threshold in (22, 44, 70):
            mask = (smooth > max(threshold, background * 2.3)).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            for x, y, width, height, n in cv2.connectedComponentsWithStats(mask)[2][1:]:
                area = width * height
                if (
                    min(width, height) < 0.10 * w
                    or max(width, height) > 0.68 * w
                    or min(x, y, w - x - width, h - y - height) < 1
                    or n / area < 0.56
                ):
                    continue
                left, right = max(0, x - 4), min(w, x + width + 4)
                top, bottom = max(0, y - 4), min(h, y + height + 4)
                inner = smooth[y : y + height, x : x + width]
                outer = (
                    smooth[top:bottom, left:right].sum(dtype=float)
                    - inner.sum(dtype=float)
                ) / ((bottom - top) * (right - left) - area)
                quality = (float(inner.mean()) + 3) / (outer + 5) * (n / area) ** 2
                if quality >= 1.1:
                    options.append((quality, i, (x, y, x + width, y + height)))

    def overlap(a, b):
        inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0, min(a[3], b[3]) - max(a[1], b[1])
        )
        return inter / (
            (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        )

    groups = []
    for point in sorted(options, key=lambda p: -p[0]):
        for group in groups:
            if overlap(group[0][2], point[2]) > 0.72:
                group.append(point)
                break
        else:
            groups.append([point])
    candidates = []
    for group in groups:
        q, i, box = group[0]
        other = next(
            (p for p in group if 0.3 * fps <= abs(p[1] - i) <= 0.72 * len(frames)), None
        )
        if other is None:
            continue
        lo, hi = sorted((i, other[1]))
        x, y, r, b = [round((a + c) * 0.5) for a, c in zip(box, other[2])]
        candidates.append(
            (
                min(q, other[0]) ** 0.7 * max(q, other[0]) ** 0.3,
                (x, y, r - x, b - y),
                (lo / fps, hi / fps),
            )
        )
    return sorted(candidates, reverse=True)


def rescue_regions(path, duration, prior_regions=()):
    import cv2
    import numpy as np

    from .config import AnalysisConfig
    from .utils import run_command

    side = 112
    fps = 24
    with open_video(path) as capture:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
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
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps={fps},scale={side}:{side}:flags=area,format=gray",
            "-frames:v",
            str(ceil(duration * fps)),
            "-threads:v",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ],
        text=False,
        timeout_s=15,
    ).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, side, side)

    def rectangle(box):
        x, y, w, h = box
        left, top = round(x * width / side), round(y * height / side)
        return (
            left,
            top,
            min(width - left, round(w * width / side)) // 2 * 2,
            min(height - top, round(h * height / side)) // 2 * 2,
        )

    proposals = []
    if len(frames) >= 6:
        for score, box, (start, end) in _transient_regions(frames, fps)[:2]:
            if score >= 1.35:
                proposals.append(
                    (rectangle(box), max(0.0, start - 0.4), min(duration, end + 0.4))
                )
        # If a window has a letterbox, the visible content can occupy only part of its rectangle.
        # Use changes in the four border profiles to time a second, bounded search of that content.
        has_whole = any(
            r["width"] >= 0.98 * width and r["height"] >= 0.98 * height
            for r in prior_regions
        )
        if has_whole:
            samples = frames.astype(np.int16)
            for r in prior_regions:
                box = tuple(r[k] for k in ("x", "y", "width", "height"))
                x, y, w, h = box
                left, top, right, bottom = (
                    round(x * side / width),
                    round(y * side / height),
                    round((x + w) * side / width),
                    round((y + h) * side / height),
                )
                if min(left, top, side - right, side - bottom) < 2:
                    continue
                lines = []
                for arr, lo, hi, a, b in (
                    (samples, left, right, top, bottom),
                    (samples.transpose(0, 2, 1), top, bottom, left, right),
                ):
                    for k in (lo, hi):
                        z = abs(arr[:, a:b, k - 1 : k + 2] - arr[:, a:b, k - 2 : k + 1])
                        lines.append(z.max(axis=2).mean(axis=1))
                strength = np.median(np.stack(lines), axis=0)
                smooth = np.convolve(strength, np.full(5, 0.2), mode="same")
                mid = int(np.argmax(smooth))
                base = np.median(smooth)
                peak = smooth[mid]
                if peak > base + 7:
                    lo = hi = mid
                    cutoff = base + 0.30 * (peak - base)
                    while lo and smooth[lo - 1] >= cutoff:
                        lo -= 1
                    while hi + 1 < len(smooth) and smooth[hi + 1] >= cutoff:
                        hi += 1
                    if hi - lo >= 0.25 * fps and hi - lo < 0.8 * len(smooth):
                        proposals.append(
                            (
                                box,
                                max(0.0, lo / fps - 0.45),
                                min(duration, (hi + 1) / fps + 0.45),
                            )
                        )
        gray = frames[:: max(1, len(frames) // 32)]
        proposals += [
            (rectangle(box), 0.0, duration)
            for box in _matte_regions(gray, prefer_fewer=True)
        ]
    return width, height, proposals
