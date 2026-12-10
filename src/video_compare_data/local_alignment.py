from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isclose
from statistics import mean, median


ALIGNMENT_MARGIN_S = 2.0
MAX_ALIGNMENT_WINDOWS = 12
MAX_WEAK_WINDOWS = 8


@dataclass(frozen=True)
class AlignmentWindow:
    episode_id: str
    start: float
    end: float
    rate: float
    offset: float


def weak_windows(candidates, hits, duration: float, minimum_score: float):
    covered = [hit["query"] for hit in hits if set(hit["kinds"]) & {"sscd", "visual", "mirror", "identical"}]
    groups = defaultdict(dict)
    for episode_id, by_kind in candidates.items():
        for kind in ("sscd", "sscd_candidate", "sscd_fallback", "sscd_probe"):
            for point in by_kind.get(kind, ()):
                q, r = point["query_s"], point["reference_s"]
                strength = point["similarity"] if kind == "sscd_probe" else 1 - point["distance"]
                if strength < minimum_score or any(span["start_s"] <= q < span["end_s"] for span in covered):
                    continue
                for shift in (0, 0.5):
                    key = episode_id, round(r - q + shift), shift
                    previous = groups[key].get(q)
                    if previous is None or strength > previous[1]:
                        groups[key][q] = r, strength

    ranked = []
    seen = set()
    for (episode_id, _, _), by_time in groups.items():
        points = sorted((q, r, strength) for q, (r, strength) in by_time.items())
        clusters = [[]]
        for point in points:
            if clusters[-1] and point[0] - clusters[-1][-1][0] > 2.0:
                clusters.append([])
            clusters[-1].append(point)
        for cluster in clusters:
            if len(cluster) < 2 and cluster[0][2] < max(0.60, minimum_score + 0.10):
                continue
            key = episode_id, tuple((q, r) for q, r, _ in cluster)
            if key in seen:
                continue
            seen.add(key)
            first, last = cluster[0][0], cluster[-1][0]
            window = AlignmentWindow(
                episode_id, max(0, first - ALIGNMENT_MARGIN_S), min(duration, last + ALIGNMENT_MARGIN_S),
                1.0, median(r - q for q, r, _ in cluster),
            )
            ranked.append((len(cluster), mean(strength for _, _, strength in cluster), first, window))
    ranked.sort(key=lambda value: (-value[0], -value[1], value[2], value[3].episode_id))

    # A strong source near one cut can otherwise consume the entire verification budget.
    by_time = defaultdict(int)
    selected = []
    for _, _, start, window in ranked:
        slot = int(start // 2)
        if by_time[slot] >= 2 or any(
            candidate.episode_id == window.episode_id and abs(candidate.offset - window.offset) < 1
            and candidate.start < window.end and window.start < candidate.end for candidate in selected
        ):
            continue
        by_time[slot] += 1
        selected.append(window)
        if len(selected) == MAX_WEAK_WINDOWS:
            break
    return selected


class LocalAlignment:
    def __init__(self, embeddings: list, query_step: float, load_window):
        import numpy as np

        self.np = np
        self.query_step = query_step
        self.load_window = load_window
        self.cache = {}
        by_time = defaultdict(list)
        for seconds, vector in embeddings:
            by_time[seconds].append(vector)
        self.query_times = np.array(sorted(by_time))
        self.query_vectors = self._normalize(np.array([by_time[t] for t in self.query_times], dtype=np.float32))

    def _normalize(self, vectors):
        norm = self.np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / self.np.maximum(norm, 1e-8)

    def align(self, window: AlignmentWindow, reference_step: float, minimum_score: float):
        np = self.np
        left = max(0, window.start * window.rate + window.offset - ALIGNMENT_MARGIN_S)
        right = max(left, window.end * window.rate + window.offset + ALIGNMENT_MARGIN_S)
        key = window.episode_id, left, right
        if key not in self.cache:
            self.cache[key] = self.load_window(*key)
        reference = self.cache[key]
        if len(reference) < 3:
            return []
        selected = (self.query_times >= window.start) & (self.query_times <= window.end)
        q = self.query_times[selected]
        if len(q) < 3:
            return []
        r = np.array([seconds for seconds, _ in reference])
        ref_vectors = self._normalize(np.array([vector for _, vector in reference], dtype=np.float32))
        similarities = self.query_vectors[selected].transpose(1, 0, 2) @ ref_vectors.T
        band = max(1.0, reference_step, self.query_step * window.rate)
        allowed = np.abs(r[None, :] - (q[:, None] * window.rate + window.offset)) <= band + 1e-6
        endpoint_scores = []
        for similarity in similarities:
            path, score = _best_path(similarity, allowed, q, r, window.rate, self.query_step, reference_step,
                                     minimum_score)
            endpoint_scores.append((score, path))
        _, path = max(endpoint_scores, key=lambda candidate: candidate[0])
        return path


def _best_path(similarity, allowed, query, reference, rate, query_step, reference_step, minimum_score):
    scores = {}
    parents = {}
    counts = {}
    best = None
    for i, j in zip(*(allowed & (similarity >= minimum_score)).nonzero()):
        cell = int(i), int(j)
        reward = float(similarity[i, j] - minimum_score) + .04
        scores[cell], counts[cell] = reward, 1
        for di in range(1, min(i, 3) + 1):
            for dj in range(1, min(j, 3) + 1):
                previous = int(i - di), int(j - dj)
                if previous not in scores:
                    continue
                dq, dr = query[i] - query[i - di], reference[j] - reference[j - dj]
                if (dq > 3.1 * query_step or dr > 3.1 * reference_step or
                        abs(dr - dq * rate) > .55 * max(reference_step, query_step * rate)):
                    continue
                skipped = max(di - 1, dj - 1)
                score = scores[previous] + reward - .10 * skipped
                if score > scores[cell] and not isclose(score, scores[cell], abs_tol=1e-7):
                    scores[cell], counts[cell], parents[cell] = score, counts[previous] + 1, previous
        if counts[cell] >= 3 and (best is None or scores[cell] > scores[best]):
            best = cell
    if best is None:
        return [], 0.0
    score = scores[best]
    path = []
    while best is not None:
        i, j = best
        path.append({"query_s": float(query[i]), "reference_s": float(reference[j]),
                     "distance": round(1 - min(1.0, float(similarity[i, j])), 4), "metric": "cosine_distance"})
        best = parents.get(best)
    return list(reversed(path)), score
