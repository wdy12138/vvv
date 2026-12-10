from __future__ import annotations

from contextlib import contextmanager
from math import ceil, floor
from pathlib import Path
from statistics import median


SHORT_MATCH_STEP = .25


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
        self.detector = cv2.SIFT_create(nfeatures=320)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.query_features = {}

    def _features(self, capture, seconds: float, cache: dict):
        time_key = round(seconds, 3)
        if time_key not in cache:
            cv = self.cv
            capture.set(cv.CAP_PROP_POS_MSEC, seconds * 1000)
            ok, image = capture.read()
            if not ok:
                cache[time_key] = None
            else:
                height, width = image.shape[:2]
                factor = min(1.0, 400 / max(height, width))
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                if factor < 1:
                    gray = cv.resize(gray, (round(width * factor), round(height * factor)), interpolation=cv.INTER_AREA)
                points, descriptors = self.detector.detectAndCompute(gray, None)
                cache[time_key] = (points, descriptors, gray.shape)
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
        ref_features = {}
        start = max(0, floor(chain[0]["query_s"] / step) - 2)
        end = min(ceil(query_duration / step), floor(chain[-1]["query_s"] / step) + 3)
        stride = max(1, ceil((end - start) / 12))
        accepted = []
        for slot in range(start, end, stride):
            # Compare within one sampling interval around the coarse temporal alignment.
            query_s = min(query_duration - .05, slot * step + .25)
            query_features = self._features(self.query, query_s, self.query_features)
            predicted = query_s * rate + offset
            options = (predicted + shift * step for shift in (0, -.25, .25, -.5, .5))
            count, reference_s = max(
                ((self._inliers(query_features, self._features(reference, t, ref_features)), t) for t in options if t >= 0),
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

        def matching_points(slot, offset):
            q = min((slot + .5) * step, query_duration - .02)
            r = q + offset
            if r < 0:
                return 0
            return self._inliers(self._features(self.query, q, self.query_features),
                                 self._features(reference, r, reference_features))

        # The index samples the reference sparsely. Seek around the coarse offset before tracing the clip.
        for slot in (seed_slot, seed_slot + 1):
            if slot * step >= query_duration:
                break
            count, offset = 0, coarse_offset
            for delta in (0, -1, 1, -2, 2, -3, 3, -4, 4):
                candidate = coarse_offset + delta * step
                support = matching_points(slot, candidate)
                if support > count:
                    count, offset = support, candidate
                if support >= 50:
                    break
            if count < 18:
                continue
            verified = {slot: count}
            for direction in (-1, 1):
                missed = 0
                for adjacent in range(slot + direction, -1 if direction == -1 else ceil(query_duration / step), direction):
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
