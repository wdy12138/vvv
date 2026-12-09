from __future__ import annotations

import json
import logging
import math
import sqlite3
from uuid import uuid4
from collections import Counter, defaultdict
from contextlib import closing
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median
from threading import Lock

from .catalog import initialize_catalog, update_series, upsert_series
from .utils import normalize_text, now_iso
from .vector_search import MAX_DHASH_DISTANCE, MilvusFrameIndex, fingerprint_values


logger = logging.getLogger(__name__)


def features(manifest: dict) -> dict:
    return {
        "sha256": manifest["source"]["sha256"],
        "duration_s": manifest["media"]["duration_s"],
        "fps": manifest["visual"]["sampling_fps"],
        "frames": [
            {key: frame.get(key) for key in ("timestamp_s", "dhash64", "mirror_dhash64", "exact_md5")}
            for frame in manifest["visual"]["frames"]
        ],
        "text": [
            {key: item.get(key) for key in ("start_s", "end_s", "text", "source")}
            for item in manifest["text_timeline"]
        ],
    }


class ReferenceLibrary:
    def __init__(self, path: Path, vector_index: MilvusFrameIndex | None = None, *, storage=None, text_index=None):
        self.path = path
        self.vector_index = vector_index
        self.index_lock = Lock()
        self.text_index = text_index
        self.text_lock = Lock()
        self.storage = storage
        if storage is not None:
            storage.initialize()
            if vector_index is not None:
                vector_index.resolve_source = storage.materialize_job
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS reference_video (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, episode TEXT NOT NULL,
                    filename TEXT NOT NULL, duration_s REAL NOT NULL, frame_count INTEGER NOT NULL,
                    text_count INTEGER NOT NULL, thumbnail TEXT, features TEXT NOT NULL
                )
            """)
            initialize_catalog(db)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(reference_video)")}
            for name, definition, json_path, default in [
                ("source_hash", "TEXT NOT NULL DEFAULT ''", "$.sha256", ""),
                ("sampling_fps", "REAL NOT NULL DEFAULT 1", "$.fps", 1),
                ("text_features", "TEXT NOT NULL DEFAULT '[]'", "$.text", "[]"),
            ]:
                if name not in columns:
                    db.execute(f"ALTER TABLE reference_video ADD COLUMN {name} {definition}")
                    db.execute(
                        f"UPDATE reference_video SET {name} = COALESCE(json_extract(features, ?), ?) "
                        "WHERE json_valid(features)", (json_path, default),
                    )
            db.execute("""
                CREATE TABLE IF NOT EXISTS visual_indexed_episode (
                    index_key TEXT NOT NULL, episode_id TEXT NOT NULL,
                    PRIMARY KEY (index_key, episode_id)
                )
            """)

    def connect(self):
        if self.storage is not None:
            return self.storage.connect()
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def add(
        self, job_id: str, title: str | None, episode: str, manifest: dict,
        metadata: dict | None = None, cover_path: str | None = None, *,
        series_id: str | None = None, asset_id: int | None = None,
    ) -> None:
        extracted = features(manifest)
        frames = manifest["visual"]["frames"]
        thumbnail = frames[len(frames) // 2].get("path") if frames else None
        with closing(self.connect()) as db, db:
            if series_id is not None:
                if not update_series(db, series_id, metadata or {}, title=title, cover_path=cover_path,
                                     cover_job_id=job_id, touch=True):
                    raise ValueError("未找到该短剧")
            else:
                if title is None:
                    raise ValueError("请填写剧名")
                series_id = upsert_series(
                    db, title, metadata or {}, cover=(job_id, cover_path) if cover_path else None,
                    timestamp=now_iso(),
                )
            series_title = db.execute("SELECT title FROM library_series WHERE id = ?", (series_id,)).fetchone()["title"]
            db.execute(
                "INSERT INTO reference_video (id, title, episode, filename, duration_s, frame_count, "
                "text_count, thumbnail, features, series_id, source_hash, sampling_fps, text_features) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, series_title, episode, manifest["source"]["filename"], extracted["duration_s"],
                 len(frames), len(extracted["text"]), thumbnail, json.dumps(extracted, ensure_ascii=False), series_id,
                 extracted["sha256"], extracted["fps"], json.dumps(extracted["text"], ensure_ascii=False)),
            )
            if self.storage is not None:
                if asset_id is None:
                    raise ValueError("入库视频缺少媒体资产")
                db.execute("UPDATE video_episodes SET asset_id = ? WHERE public_id = ?", (asset_id, job_id))

    def sync_index(self, episode_id: str | None = None, *, rebuild: bool = False) -> int:
        if self.vector_index is None:
            return 0
        index = self.vector_index
        with self.index_lock:
            created = index.initialize()
            with closing(self.connect()) as reader, closing(self.connect()) as writer:
                if created or rebuild:
                    with writer:
                        writer.execute("DELETE FROM visual_indexed_episode WHERE index_key = ?", (index.key,))
                asset_column = ", (SELECT asset_id FROM video_episodes WHERE public_id = r.id) AS asset_id" if self.storage else ""
                sql = f"""
                    SELECT r.id, r.filename, r.features{asset_column} FROM reference_video r
                    WHERE NOT EXISTS (
                        SELECT 1 FROM visual_indexed_episode i WHERE i.episode_id = r.id AND i.index_key = ?
                    )
                """
                args = (index.key,)
                if episode_id:
                    sql += " AND r.id = ?"
                    args += (episode_id,)
                count = 0
                for row in reader.execute(sql, args):
                    asset = {"asset_id": row["asset_id"]} if self.storage else {}
                    index.add(row["id"], row["filename"], json.loads(row["features"]), **asset)
                    with writer:
                        insert = "INSERT IGNORE INTO" if self.storage else "INSERT OR IGNORE INTO"
                        writer.execute(insert + " visual_indexed_episode VALUES (?, ?)", (index.key, row["id"]))
                    count += 1
                return count

    def list(self) -> list[dict]:
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(
                "SELECT id, title, episode, duration_s, frame_count, text_count, thumbnail, series_id "
                "FROM reference_video ORDER BY title, episode, id"
            )]

    def sync_text_index(self, episode_id: str | None = None):
        """Rebuild the derived dialogue index for reference episodes missing this model version."""
        index = self.text_index
        if index is None:
            return 0, True
        updated = 0
        with self.text_lock, closing(self.connect()) as db:
            semantic = index.prepare()
            semantic_ready = semantic
            versions = index.versions()
            if episode_id:
                ids = db.execute("SELECT id FROM reference_video WHERE id = ?", (episode_id,))
            else:
                ids = db.execute("SELECT id FROM reference_video")
            for item in ids:
                ref = item["id"]
                if index.is_current(versions.get(ref), semantic):
                    continue
                row = db.execute("SELECT text_features FROM reference_video WHERE id = ?", (ref,)).fetchone()
                if index.replace(ref, json.loads(row["text_features"] or "[]"), semantic=semantic):
                    updated += 1
                else:
                    semantic_ready = False
        return updated, semantic_ready

    def compare(self, manifest: dict, job_id: str, *, audit_lexical: bool = False) -> dict:
        query = features(manifest)
        if self.text_index is not None:
            query["text"] = self.text_index.recover_subtitles(job_id, query["text"])
        candidates = None
        warnings = []
        text_audit = {} if audit_lexical else None
        if audit_lexical and (self.text_index is None or self.text_index.mysql_index is None):
            raise ValueError("对比字面检索需要配置 SQLite FTS5 与 MySQL ngram")
        if self.vector_index is not None and query["frames"]:
            try:
                self.sync_index()
                candidates = self.vector_index.find(job_id, manifest["source"]["filename"], query)
            except Exception:
                logger.exception("Milvus 检索失败，回退到本地 dHash")
                warnings.append("Milvus 或 SSCD 暂不可用，本次已使用本地 dHash 比对。")
        text_candidates = None
        text_backend = "direct" if query["text"] else "none"
        if self.text_index is not None and query["text"]:
            try:
                _, semantic_ready = self.sync_text_index()
                mysql = self.text_index.lexical_backend == "mysql_ngram" and not audit_lexical
                if mysql:
                    try:
                        self.text_index.sync_mysql()
                    except Exception:
                        logger.exception("MySQL ngram 索引未准备就绪，回退到 FTS5")
                        warnings.append("MySQL ngram 索引未准备就绪，字面检索使用 FTS5。")
                        mysql = False
                raw_pairs, text_backend, text_warnings = self.text_index.find(
                    query["text"], job_id, semantic=semantic_ready, mysql=mysql, audit=text_audit,
                )
                if not semantic_ready and text_backend != "none":
                    warnings.append("部分参考对白的 BGE 索引未完成，本次仅使用字面检索。")
                warnings.extend(text_warnings)
                text_candidates = {ref: _group_text_pairs(pairs) for ref, pairs in raw_pairs.items()}
            except Exception:
                if audit_lexical:
                    raise
                logger.exception("文字索引检索失败，回退到本地文字比对")
                text_backend = "direct"
                warnings.append("文字索引暂不可用，本次已使用本地文字比对。")
        hits = []
        shadow_hits = []
        shadow_groups = {ref: _group_text_pairs(pairs)
                         for ref, pairs in text_audit.pop("mysql_pairs", {}).items()} if audit_lexical else {}
        total = visual = text = 0
        columns = "id, title, episode, duration_s, frame_count, text_count"
        columns += ", features" if candidates is None else ", source_hash, sampling_fps"
        load_text = bool(query["text"]) and text_candidates is None
        if candidates is not None and load_text:
            columns += ", text_features"
        with closing(self.connect()) as db:
            for row in db.execute(
                f"SELECT {columns} FROM reference_video WHERE id != ? ORDER BY id", (job_id,),
            ):
                reference = json.loads(row["features"]) if candidates is None else {
                    "sha256": row["source_hash"], "duration_s": row["duration_s"],
                    "fps": row["sampling_fps"],
                    "text": json.loads(row["text_features"] or "[]") if load_text and row["text_count"] else [],
                }
                total += 1
                visual += bool(row["frame_count"])
                text += bool(row["text_count"])
                descriptor = {key: row[key] for key in ("id", "title", "episode")}
                anchors = None if candidates is None else candidates.get(row["id"], {})
                text_groups = text_candidates.get(row["id"], []) if text_candidates is not None else None
                hits.extend(compare_reference(query, reference, descriptor, anchors=anchors, text_groups=text_groups))
                if audit_lexical:
                    shadow_hits.extend(compare_reference(query, reference, descriptor, anchors=anchors,
                                                        text_groups=shadow_groups.get(row["id"], [])))
        def hit_order(hit):
            return -hit["score"], -hit["preview"]["duration_s"], hit["reference_video"]["id"]

        hits.sort(key=hit_order)
        report = {
            "schema_version": "1.0",
            "job_id": job_id,
            "revision": uuid4().hex,
            "status": "completed" if total else "empty_library",
            "scope": {"episodes": total, "visual": visual, "text": text},
            "hit_count": len(hits),
            "hits": hits[:100],
            "visual_backend": "milvus" if candidates is not None else "sqlite",
            "text_backend": text_backend,
            "bge_vector_store": "milvus" if text_backend.endswith("+bge") else None,
            "warnings": warnings,
        }
        if audit_lexical:
            shadow_hits.sort(key=hit_order)
            report["lexical_audit"] = _lexical_audit(text_audit.get("cues", []), hits, shadow_hits)
        return report


def _lexical_audit(cues, fts_hits, mysql_hits):
    def metrics(field):
        totals = {"fts5": 0, "mysql_ngram": 0, "common": 0, "different_cues": 0}
        for cue in cues:
            left = set(cue[field]["fts5"])
            right = set(cue[field]["mysql_ngram"])
            totals["fts5"] += len(left)
            totals["mysql_ngram"] += len(right)
            totals["common"] += len(left & right)
            totals["different_cues"] += left != right
        return totals

    def comparable(hits, backend):
        # Only the lexical source label changes when the evidence and its score are the same.
        result = []
        for hit in hits:
            pairs = []
            for pair in hit["pairs"]:
                retrieval = {("lexical" if key == backend else key): score
                             for key, score in pair.get("retrieval", {}).items()}
                pairs.append(pair | {"retrieval": retrieval})
            result.append(hit | {"pairs": pairs})
        return result

    def times(hits):
        def ranges(item):
            return tuple(item[side][key] for side in ("query", "reference") for key in ("start_s", "end_s"))

        return [(hit["reference_video"]["id"], ranges(hit), [ranges(pair) for pair in hit["pairs"]]) for hit in hits]

    return {
        "cue_count": len(cues),
        "candidates": metrics("candidates"),
        "lexical_matches": metrics("lexical_matches"),
        "candidate_order_differences": sum(cue["candidates"]["fts5"] != cue["candidates"]["mysql_ngram"] for cue in cues),
        "final_hit_counts": {"fts5": len(fts_hits), "mysql_ngram": len(mysql_hits)},
        "final_times_equal": times(fts_hits) == times(mysql_hits),
        "final_hits_equal": comparable(fts_hits, "fts5") == comparable(mysql_hits, "mysql_ngram"),
        "mysql_ngram_hits": mysql_hits[:100],
        "cue_differences": [cue for cue in cues if any(cue[field]["fts5"] != cue[field]["mysql_ngram"]
                            for field in ("candidates", "lexical_matches"))],
    }


def _visual_anchors(query: dict, reference: dict, mirrored: bool) -> list[dict]:
    key = "mirror_dhash64" if mirrored else "dhash64"
    step = max(1 / query["fps"], 1 / reference["fps"])
    right = [(frame, int.from_bytes(value, "big"))
             for frame, value in fingerprint_values(reference["frames"], "dhash64")]

    def pairs():
        for q, value in fingerprint_values(query["frames"], key):
            q_hash = int.from_bytes(value, "big")
            for r, r_hash in right:
                distance = (q_hash ^ r_hash).bit_count()
                if not mirrored and q.get("exact_md5") and q["exact_md5"] == r.get("exact_md5"):
                    distance = 0
                if distance <= MAX_DHASH_DISTANCE:
                    yield {"query_s": q["timestamp_s"], "reference_s": r["timestamp_s"],
                           "distance": distance, "mirrored": mirrored}

    return sorted(_chains_for_rate(pairs(), step, 1), key=lambda group: (
        -len(group), sum(item["distance"] for item in group),
    ))[:12]


def _chains_for_rate(anchors, step: float, rate: float, shift: float = 0):
    offsets: dict[int, dict[float, dict]] = defaultdict(dict)
    tolerance = step * max(1, rate)
    for anchor in anchors:
        q, r = anchor["query_s"], anchor["reference_s"]
        bucket = offsets[round((r - q * rate) / tolerance + shift)]
        previous = bucket.get(q)
        if previous is None or anchor["distance"] < previous["distance"]:
            bucket[q] = anchor
    chains = []
    for bucket in offsets.values():
        chain: list[dict] = []
        for anchor in sorted(bucket.values(), key=lambda item: item["query_s"]):
            if chain:
                q_gap = anchor["query_s"] - chain[-1]["query_s"]
                r_gap = anchor["reference_s"] - chain[-1]["reference_s"]
                if not (0 < q_gap <= step * 3.1 and 0 < r_gap <= tolerance * 3.1):
                    if len(chain) >= 3:
                        chains.append(chain)
                    chain = []
            chain.append(anchor)
        if len(chain) >= 3:
            chains.append(chain)
    return chains


def _timed_chains(anchors: list[dict], step: float):
    # Rotation queries may return the same pair several times. Keep its best distance.
    pairs = {}
    for anchor in sorted(anchors, key=lambda row: row["distance"]):
        pairs.setdefault((anchor["query_s"], anchor["reference_s"]), anchor)
    if len({q for q, _ in pairs}) < 3:
        return []
    ranked = {}
    rates = [1.0] + [value / 20 for value in range(10, 51) if value != 20]
    for rate in rates:
        for shift in ((0,) if rate == 1 else (0, 0.5)):
            for chain in _chains_for_rate(pairs.values(), step, rate, shift):
                offsets = [point["reference_s"] - rate * point["query_s"] for point in chain]
                midpoint = median(offsets)
                error = sum(abs(value - midpoint) for value in offsets)
                key = tuple((point["query_s"], point["reference_s"]) for point in chain)
                rank = (-len(chain), sum(row["distance"] for row in chain), round(error, 6), abs(rate - 1))
                if key not in ranked or rank < ranked[key][0]:
                    ranked[key] = (rank, chain, rate)
    return [(chain, rate) for _, chain, rate in sorted(ranked.values(), key=lambda item: item[0])[:12]]


def _text_matches(query: dict, reference: dict) -> list[list[dict]]:
    def segments(payload):
        seen = set()
        for item in payload["text"]:
            text = normalize_text(item["text"])
            key = (round(item["start_s"] / 2), text)
            if len(text) >= 7 and key not in seen:
                seen.add(key)
                yield item, text[:500]

    def shingles(text):
        return {text[i:i + 3] for i in range(len(text) - 2)}

    lookup: dict[str, set[int]] = defaultdict(set)
    right = list(segments(reference))
    for index, (_, text) in enumerate(right):
        for token in shingles(text):
            lookup[token].add(index)
    pairs = []
    for q, q_text in segments(query):
        candidates: Counter[int] = Counter()
        for token in shingles(q_text):
            candidates.update(lookup[token])
        for index, shared in candidates.most_common(30):
            if shared < 3:
                break
            r, r_text = right[index]
            score = SequenceMatcher(None, q_text, r_text, autojunk=False).ratio()
            if score < .76:
                continue
            pairs.append({
                "query": q, "reference": r, "similarity": round(score, 3),
            })

    return _group_text_pairs(pairs)


def _group_text_pairs(pairs: list[dict]) -> list[list[dict]]:
    groups = {}
    # Two bucket origins keep close offsets together when they straddle a boundary.
    for shift in (0, 3):
        by_offset = defaultdict(list)
        for pair in pairs:
            offset = pair["reference"]["start_s"] - pair["query"]["start_s"]
            by_offset[math.floor((offset + shift) / 6)].append(pair)
        for bucket in by_offset.values():
            chains = [[]]
            for pair in sorted(bucket, key=lambda item: (item["query"]["start_s"], -item["similarity"])):
                chain = chains[-1]
                if chain:
                    gaps = [pair[side]["start_s"] - chain[-1][side]["start_s"] for side in ("query", "reference")]
                    if min(gaps) < .35:
                        continue
                    if max(gaps) > 28:
                        chain = []
                        chains.append(chain)
                chain.append(pair)
            for chain in chains:
                first = chain[0]
                # A single cue is strong enough only with very close wording.
                retrieval = first.get("retrieval", {"fts5": first["similarity"]})
                lexical = max(retrieval.get("fts5", 0), retrieval.get("mysql_ngram", 0))
                if len(chain) == 1 and (
                    lexical < .9 or min(len(normalize_text(first[side]["text"])) for side in ("query", "reference")) < 16
                ):
                    continue
                if all(p.get("retrieval", {}).keys() == {"bge"} for p in chain) and any(
                    len({normalize_text(p[side]["text"]) for p in chain}) < 2 for side in ("query", "reference")
                ):
                    continue
                signature = tuple((p["query"]["start_s"], p["reference"]["start_s"]) for p in chain)
                groups[signature] = chain
    return list(groups.values())


def _span(start: float, end: float, duration: float) -> dict:
    return {"start_s": round(max(0, start), 3), "end_s": round(min(end, duration), 3)}


def _overlap(a: dict, b: dict) -> bool:
    return all(
        min(a[side]["end_s"], b[side]["end_s"]) - max(a[side]["start_s"], b[side]["start_s"])
        > 0.3 * min(a[side]["end_s"] - a[side]["start_s"], b[side]["end_s"] - b[side]["start_s"])
        for side in ("query", "reference")
    )


def compare_reference(
    query: dict, reference: dict, descriptor: dict, *, anchors: dict | None = None,
    text_groups: list[list[dict]] | None = None,
) -> list[dict]:
    matches: list[dict] = []
    if anchors is None:
        chains = [(kind, chain, 1) for kind, mirror in (("visual", False), ("mirror", True))
                  for chain in _visual_anchors(query, reference, mirror)]
    else:
        step = max(1 / query["fps"], 1 / reference["fps"])
        chains = [(kind, chain, rate) for kind, points in anchors.items()
                  for chain, rate in _timed_chains(points, step)]
    for kind, chain, rate in chains:
        query_interval = 1 / query["fps"]
        reference_interval = rate * query_interval if rate != 1 else 1 / reference["fps"]
        distance = median(point["distance"] for point in chain)
        penalty = distance * 36 if kind == "sscd" else distance
        matches.append({
            "query": _span(chain[0]["query_s"], chain[-1]["query_s"] + query_interval, query["duration_s"]),
            "reference": _span(chain[0]["reference_s"], chain[-1]["reference_s"] + reference_interval,
                               reference["duration_s"]),
            "anchors": chain[:30], "anchor_count": len(chain), "pairs": [], "kinds": [kind],
            "reference_rate": rate,
            "score": min(98, round(82 + min(len(chain), 12) - penalty)),
        })
    if text_groups is None:
        text_groups = _text_matches(query, reference)
    for pairs in text_groups:
        text = {
            side: _span(min(pair[side]["start_s"] for pair in pairs), max(pair[side]["end_s"] for pair in pairs), data["duration_s"])
            for side, data in (("query", query), ("reference", reference))
        }
        text.update(anchors=[], anchor_count=0, pairs=pairs[:20], kinds=["text"],
                    score=min(95, round(50 + median(pair["similarity"] for pair in pairs) * 30 + min(len(pairs), 5) * 2)))
        matches.append(text)
    if query["sha256"] and query["sha256"] == reference["sha256"]:
        matches.append({
            "query": _span(0, query["duration_s"], query["duration_s"]),
            "reference": _span(0, reference["duration_s"], reference["duration_s"]),
            "score": 100, "kinds": ["identical"], "anchors": [], "anchor_count": 0, "pairs": [],
        })

    unique: list[dict] = []
    for hit in sorted(matches, key=lambda item: -item["score"]):
        existing = next((item for item in unique if _overlap(item, hit)), None)
        if existing is not None:
            if hit["pairs"] and not existing["pairs"]:
                existing["pairs"] = hit["pairs"]
                existing["kinds"] += ["text"] if "text" not in existing["kinds"] else []
            if hit["anchors"] and not existing["anchors"]:
                existing["anchors"] = hit["anchors"]
                existing["anchor_count"] = hit["anchor_count"]
                existing["kinds"] += hit["kinds"][:1] if hit["kinds"][0] not in existing["kinds"] else []
            if hit.get("reference_rate", 1) != 1 and "reference_rate" not in existing and "identical" not in existing["kinds"]:
                existing["query"], existing["reference"] = hit["query"], hit["reference"]
                existing["reference_rate"] = hit["reference_rate"]
            continue
        unique.append(hit)
    for hit in unique:
        query_duration = hit["query"]["end_s"] - hit["query"]["start_s"]
        reference_duration = (hit["reference"]["end_s"] - hit["reference"]["start_s"]) / hit.get("reference_rate", 1)
        frames = max(0, math.floor(25 * min(60, query_duration, reference_duration) + 1e-7))
        hit["preview"] = {"duration_s": frames / 25, "frame_count": frames, "fps": 25}
        hit["reference_video"] = descriptor
    return [hit for hit in unique if hit["preview"]["frame_count"]]
