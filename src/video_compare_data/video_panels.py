from __future__ import annotations

from dataclasses import dataclass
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
    with open_video(path) as capture:
        for fraction in np.linspace(.06, .94, 12):
            capture.set(cv2.CAP_PROP_POS_MSEC, duration_s * fraction * 1000)
            ok, frame = capture.read()
            if not ok:
                continue
            height, width = frame.shape[:2]
            factor = min(1.0, 560 / max(height, width))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if factor < 1:
                gray = cv2.resize(gray, (round(width * factor), round(height * factor)), interpolation=cv2.INTER_AREA)
            samples.append(gray >= 17)
    if len(samples) < 6 or len({frame.shape for frame in samples}) != 1:
        return None
    regions = _fixed_regions(np.stack(samples))
    if not regions:
        return None
    sample_height, sample_width = samples[0].shape
    rectangles = []
    for x, y, w, h in regions:
        left, top = round(x * width / sample_width), round(y * height / sample_height)
        right, bottom = round((x + w) * width / sample_width), round((y + h) * height / sample_height)
        crop_width, crop_height = (right - left) // 2 * 2, (bottom - top) // 2 * 2
        if min(crop_width, crop_height) < 32:
            return None
        rectangles.append((left, top, crop_width, crop_height))
    return VideoPanels(width, height, rectangles)


def _fixed_regions(samples):
    import cv2
    import numpy as np

    count, height, width = samples.shape
    stable = np.count_nonzero(samples, axis=0) >= ceil(count * .25)
    kernel_size = max(3, int(min(width, height) * .012)) | 1
    filled = cv2.morphologyEx(stable.astype(np.uint8), cv2.MORPH_CLOSE,
                              np.ones((kernel_size, kernel_size), np.uint8))
    _, _, components, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    regions = []
    for x, y, w, h, area in components[1:]:
        if w < width * .12 or h < height * .10 or w * h < width * height * .04 or area < w * h * .68:
            continue
        regions.append(tuple(map(int, (x, y, w, h))))
    if not 2 <= len(regions) <= 8:
        return []

    simultaneous = np.ones(count, dtype=bool)
    for i, (x, y, w, h) in enumerate(regions):
        crop = samples[:, y:y + h, x:x + w]
        simultaneous &= crop.mean(axis=(1, 2)) >= .18
        # Stable, mostly dark gutters distinguish separate panels from brightness changes within a shot.
        gutters = [stable[y:y + h, x - 2:x] if x >= 2 else None,
                   stable[y:y + h, x + w:x + w + 2] if x + w <= width - 2 else None,
                   stable[y - 2:y, x:x + w] if y >= 2 else None,
                   stable[y + h:y + h + 2, x:x + w] if y + h <= height - 2 else None]
        if sum(gutter is None or gutter.mean() <= .18 for gutter in gutters) < 3:
            return []
        for ox, oy, ow, oh in regions[:i]:
            if x < ox + ow and ox < x + w and y < oy + oh and oy < y + h:
                return []
    if simultaneous.sum() < ceil(count * .75):
        return []
    return sorted(regions, key=lambda region: (region[1], region[0]))
