from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from math import ceil, floor, isfinite
from pathlib import Path
from statistics import median


SHORT_MATCH_STEP = .25
SHORT_MATCH_WINDOW_SLOTS = 8


@lru_cache(maxsize=256)
def _sift_features(shape: tuple[int, int], pixels: bytes):
    import cv2
    import numpy as np

    # Exact grayscale pixels also identify the same frame across different queries.
    gray = np.frombuffer(pixels, dtype=np.uint8).reshape(shape)
    points, descriptors = cv2.SIFT_create(nfeatures=320).detectAndCompute(gray, None)
    return points, descriptors, shape


@contextmanager
def open_video(path: Path):
    import cv2

    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        if not capture.isOpened():
            raise OSError(f"无法读取画面以核验裁剪匹配：{path.name}")
        yield capture
    finally:
        capture.release()


class CropVerifier:
    def __init__(self, query):
        import cv2

        self.cv = cv2
        self.query = query
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.query_features = {}
        self.short_query_features = {}

    def _gray_frame(self, image):
        cv = self.cv
        height, width = image.shape[:2]
        factor = min(1.0, 400 / max(height, width))
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if factor < 1:
            gray = cv.resize(gray, (round(width * factor), round(height * factor)), interpolation=cv.INTER_AREA)
        return gray

    def _describe(self, gray):
        return _sift_features(gray.shape, gray.tobytes())

    def _features(self, capture, seconds: float, cache: dict):
        time_key = round(seconds, 3)
        if time_key not in cache:
            cv = self.cv
            capture.set(cv.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, image = capture.read()
            cache[time_key] = self._describe(self._gray_frame(image)) if ok else None
        return cache[time_key]

    def _inliers(self, query_features, reference_features) -> int:
        import numpy as np

        if query_features is None or reference_features is None:
            return 0
        left, query_desc, (height, width) = query_features
        right, ref_desc, _ = reference_features
        if query_desc is None or ref_desc is None or min(len(query_desc), len(ref_desc)) < 10:
            return 0
        matches = []
        for pair in self.matcher.knnMatch(query_desc, ref_desc, k=2):
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                matches.append(pair[0])
        if len(matches) < 10:
            return 0
        source = np.float32([left[m.queryIdx].pt for m in matches])
        target = np.float32([right[m.trainIdx].pt for m in matches])
        matrix, mask = self.cv.estimateAffine2D(source, target, ransacReprojThreshold=3)
        if matrix is None or abs(np.linalg.det(matrix[:, :2])) < .02:
            return 0
        points = source[mask.ravel().astype(bool)]
        count = len(points)
        if count < 10 or count < len(matches) * .5:
            return 0
        spread = np.ptp(points, axis=0)
        return count if spread[0] >= width * .16 and spread[1] >= height * .16 else 0

    def verify(self, reference, chain: list[dict], rate: float, *, query_duration: float, step: float) -> list[dict]:
        offset = median(point["reference_s"] - point["query_s"] * rate for point in chain)
        start = max(0, floor(chain[0]["query_s"] / step) - 2)
        end = min(ceil(query_duration / step), floor(chain[-1]["query_s"] / step) + 3)
        stride = max(1, ceil((end - start) / 12))
        probes = []
        for slot in range(start, end, stride):
            # Compare within one sampling interval around the coarse temporal alignment.
            query_s = min(query_duration - .05, slot * step + .25)
            predicted = query_s * rate + offset
            options = tuple(predicted + shift * step for shift in (0, -.25, .25, -.5, .5))
            probes.append((slot, query_s, options))
        query_frames = _FeatureWindow(self, self.query, self.query_features)
        reference_frames = _FeatureWindow(self, reference, {})
        # Long queries can have sparse probes. Skip the gaps instead of decoding them.
        query_frames.prepare((query_s for _, query_s, _ in probes), max_gap_s=1.)
        reference_frames.prepare((t for _, _, options in probes for t in options), max_gap_s=1.)
        accepted = []
        for slot, query_s, options in probes:
            query_features = query_frames.at(query_s)
            count, reference_s = max(
                ((self._inliers(query_features, reference_frames.at(t)), t) for t in options if t >= 0),
                key=lambda match: match[0], default=(0, 0.),
            )
            if count:
                accepted.append({
                    "query_s": slot * step,
                    "reference_s": max(0., reference_s - (query_s - slot * step) * rate),
                    "geometry_inliers": count,
                    "metric": "geometry",
                    "distance": .08 + 2 / count,
                    "mirrored": False,
                })
        return accepted if len(accepted) >= 3 else []

    def verify_short_match(self, reference, probe, query_duration: float, reference_features: dict) -> list[dict]:
        step = SHORT_MATCH_STEP
        seed_slot = floor(probe["query_s"] / step)
        coarse_offset = probe["reference_s"] - probe["query_s"]
        end_slot = ceil(query_duration / step)
        query_frames = _FeatureWindow(self, self.query, self.short_query_features)
        reference_frames = _FeatureWindow(self, reference, reference_features)
        query_window = None

        def query_time(slot):
            return min((slot + .5) * step, query_duration - .02)

        def window_slots(slot):
            start = slot // SHORT_MATCH_WINDOW_SLOTS * SHORT_MATCH_WINDOW_SLOTS
            return range(start, min(end_slot, start + SHORT_MATCH_WINDOW_SLOTS))

        def matching_points(slot, offset):
            nonlocal query_window
            q = query_time(slot)
            r = q + offset
            if r < 0:
                return 0
            window = window_slots(slot)
            if window != query_window:
                query_window = window
                query_frames.prepare(query_time(index) for index in window)
            return self._inliers(query_frames.at(q), reference_frames.at(r))

        # Read the seed's offset candidates together before tracing the clip.
        seed_slots = range(seed_slot, min(seed_slot + 2, end_slot))
        deltas = (0, -1, 1, -2, 2, -3, 3, -4, 4)
        for slot in seed_slots:
            reference_frames.prepare(query_time(slot) + (coarse_offset + delta * step) for delta in deltas)
            count, offset = 0, coarse_offset
            for delta in deltas:
                candidate = coarse_offset + delta * step
                support = matching_points(slot, candidate)
                if support > count:
                    count, offset = support, candidate
                if support >= 50:
                    break
            if count < 18:
                continue
            verified = {slot: count}
            reference_window = None
            for direction in (-1, 1):
                missed = 0
                for adjacent in range(slot + direction, -1 if direction == -1 else end_slot, direction):
                    window = window_slots(adjacent)
                    if window != reference_window:
                        reference_window = window
                        reference_frames.prepare(
                            query_time(index) + (offset + delta)
                            for index in window for delta in (0., -.125, .125)
                        )
                    count = matching_points(adjacent, offset)
                    if count < 16:
                        count = max(matching_points(adjacent, offset + delta) for delta in (-.125, .125))
                    if count >= 16:
                        verified[adjacent] = count
                        missed = 0
                    else:
                        missed += 1
                        if missed == 2:
                            break
            if len(verified) >= 3:
                return [{"query_s": slot * step, "reference_s": max(0., slot * step + offset),
                         "geometry_inliers": count, "metric": "geometry", "geometry_short": True,
                         "distance": .08 + 2 / count, "mirrored": False}
                        for slot, count in sorted(verified.items())]
        return []


class _FeatureWindow:
    def __init__(self, verifier: CropVerifier, capture, features: dict):
        self.verifier = verifier
        self.cv = verifier.cv
        self.capture = capture
        self.features = features
        self.fps = capture.get(self.cv.CAP_PROP_FPS)
        self.images = {}

    def _frame_number(self, seconds: float) -> int:
        # Match the FFmpeg capture's rounding for CAP_PROP_POS_MSEC.
        milliseconds = seconds * 1000
        return floor(milliseconds / 1000 * self.fps + .5)

    def prepare(self, timestamps, *, max_gap_s: float | None = None):
        self.images.clear()
        fps = self.fps
        if not isfinite(fps) or fps <= 0:
            return
        requested = {}
        for seconds in timestamps:
            if seconds >= 0:
                frame = self._frame_number(seconds)
                if frame not in self.features:
                    requested.setdefault(frame, seconds)
        if not requested:
            return
        if max_gap_s is None:
            self._decode(requested, min(requested), max(requested))
            return
        frames = sorted(requested)
        start = previous = frames[0]
        for frame in frames[1:]:
            if frame - previous > max_gap_s * fps:
                self._decode(requested, start, previous)
                start = frame
            previous = frame
        self._decode(requested, start, previous)

    def _decode(self, requested, start: int, end: int):
        fps = self.fps
        cv = self.cv
        capture = self.capture
        if not capture.set(cv.CAP_PROP_POS_MSEC, requested[start] * 1000):
            return
        for frame in range(start, end + 1):
            if not capture.grab():
                break
            if frame not in requested:
                continue
            # Preserve individual seek behavior when the decoder cannot confirm a constant frame grid.
            position = capture.get(cv.CAP_PROP_POS_FRAMES)
            timestamp = capture.get(cv.CAP_PROP_POS_MSEC) / 1000
            if position != frame + 1 or not isfinite(timestamp) or abs(timestamp * fps - frame) > .25:
                break
            ok, image = capture.retrieve()
            if ok:
                self.images[frame] = self.verifier._gray_frame(image)

    def at(self, seconds: float):
        if isfinite(self.fps) and self.fps > 0 and seconds >= 0:
            frame = self._frame_number(seconds)
            if frame in self.images:
                self.features[frame] = self.verifier._describe(self.images.pop(frame))
            if frame in self.features:
                return self.features[frame]
        fallback = self.features.setdefault("time", {})
        return self.verifier._features(self.capture, seconds, fallback)
