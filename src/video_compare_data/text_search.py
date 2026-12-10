from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
from collections import defaultdict
from contextlib import closing
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from threading import Lock

from .config import runtime_text_sources
from .ffmpeg_service import parse_subtitle_file
from .text_mysql import MySQLDialogueIndex
from .text_vectors import MilvusDialogueIndex
from .utils import normalize_text, sha256_file
from .vector_search import batches


logger = logging.getLogger(__name__)
SOURCE_DIALOGUE = {"embedded_subtitle", "asr"}
LEXICAL_THRESHOLD = .76
SEMANTIC_THRESHOLD = .73
SEGMENT_FIELDS = ("start_s", "end_s", "source", "text", "normalized")


def _segment_key(episode_id, row):
    values = [episode_id, float(row["start_s"]), float(row["end_s"]), row["source"], row["text"], row["normalized"]]
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def _chinese_converter():
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    return OpenCC("t2s")


def dialogue_segments(timeline: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    seen = set()
    converter = _chinese_converter()
    for item in sorted(timeline, key=lambda part: (
        part["start_s"], part.get("source") != "embedded_subtitle", part["end_s"]
    )):
        text = item["text"].strip()
        search_text = converter.convert(text) if converter else text
        normalized = normalize_text(search_text)
        if len(normalized) < 7 or item["end_s"] <= item["start_s"]:
            continue
        source = item.get("source")
        if source not in (SOURCE_DIALOGUE | {"ocr"}):
            continue
        primary = source in SOURCE_DIALOGUE
        key = (primary, round(item["start_s"] / 2), normalized)
        if key in seen:
            continue
        seen.add(key)
        groups[primary].append({**item, "text": text, "search_text": search_text, "normalized": normalized[:500]})
    return groups[True] or groups[False]


class BGEEncoder:
    dimensions = 512

    def __init__(self, directory: Path):
        # Include the tokenizer in the key because it is part of the encoder.
        model = sha256_file(directory / "model.safetensors")
        tokenizer = sha256_file(directory / "tokenizer.json")
        self.version = f"{model}:{tokenizer}:cls-v1"
        self.directory = directory
        self.tokenizer = None
        self.model = None
        self.lock = Lock()

    def encode(self, texts: list[str]):
        import torch
        from transformers import AutoModel, AutoTokenizer

        with self.lock, torch.inference_mode():
            if self.model is None:
                self.tokenizer = AutoTokenizer.from_pretrained(self.directory, local_files_only=True)
                self.model = AutoModel.from_pretrained(
                    self.directory, local_files_only=True, use_safetensors=True, add_pooling_layer=False,
                ).eval()
            for start in range(0, len(texts), 24):
                tokens = self.tokenizer(
                    texts[start:start + 24], padding=True, truncation=True, max_length=192, return_tensors="pt",
                )
                vectors = self.model(**tokens).last_hidden_state[:, 0, :].float()
                norms = vectors.norm(dim=1, keepdim=True)
                if vectors.shape[1] != self.dimensions or not torch.isfinite(vectors).all() or (norms == 0).any():
                    raise ValueError("BGE 未返回有效的 512 维文本向量")
                yield from (vectors / norms).numpy()


class TextIndex:
    def __init__(self, path: Path, encoder: BGEEncoder | None = None, *, jobs_dir: Path | None = None,
                 vector_index: MilvusDialogueIndex | None = None,
                 min_semantic_score: float = SEMANTIC_THRESHOLD, text_sources: frozenset[str] | None = None):
        if not 0 < min_semantic_score <= 1:
            raise ValueError("BGE_MIN_SCORE 应在 (0, 1] 内")
        if (encoder is None) != (vector_index is None):
            raise ValueError("BGE 模型与 Milvus 文字向量索引必须同时配置")
        self.path = path
        self.encoder = encoder
        self.vector_index = vector_index
        self.mysql_index = None
        self.lexical_backend = "fts5"
        self.jobs_dir = jobs_dir
        self.text_sources = text_sources
        self.lexical_version = "fts5-trigram-t2s-v1" if _chinese_converter() else "fts5-trigram-v1"
        if text_sources is not None:
            self.lexical_version += "-" + "-".join(sorted(text_sources))
        self.legacy_version = f"{self.lexical_version}:{encoder.version}" if encoder else None
        self.min_semantic_score = min_semantic_score
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS indexed_dialogue (
                    episode_id TEXT PRIMARY KEY, version TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS dialogue_segment (
                    id INTEGER PRIMARY KEY, episode_id TEXT NOT NULL,
                    start_s REAL NOT NULL, end_s REAL NOT NULL, source TEXT NOT NULL,
                    text TEXT NOT NULL, normalized TEXT NOT NULL, embedding BLOB, segment_key TEXT
                );
                CREATE INDEX IF NOT EXISTS dialogue_segment_episode ON dialogue_segment(episode_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS dialogue_fts USING fts5(
                    normalized, tokenize='trigram'
                );
            """)
            db.execute("BEGIN IMMEDIATE")
            if "segment_key" not in {row["name"] for row in db.execute("PRAGMA table_info(dialogue_segment)")}:
                db.execute("ALTER TABLE dialogue_segment ADD COLUMN segment_key TEXT")
            db.execute("CREATE UNIQUE INDEX IF NOT EXISTS dialogue_segment_key ON dialogue_segment(segment_key)")

    @property
    def version(self):
        if self.vector_index is not None:
            return f"{self.legacy_version}:milvus:{self.vector_index.key}"
        return self.lexical_version

    @classmethod
    def from_env(cls, jobs_dir: Path):
        path = os.getenv("TEXT_INDEX_PATH")
        model = os.getenv("BGE_MODEL_DIR")
        if not path and not model:
            return None
        uri = os.getenv("MILVUS_URI")
        if model and not uri:
            raise ValueError("配置 BGE_MODEL_DIR 时需同时配置 MILVUS_URI")
        encoder = BGEEncoder(Path(model)) if model else None
        text_sources = runtime_text_sources()
        source_version = ":" + ",".join(sorted(text_sources))
        vector_index = MilvusDialogueIndex(uri, encoder.version + source_version, encoder.dimensions) if encoder else None
        return cls(Path(path) if path else jobs_dir.parent / "video-dialogue.sqlite3", encoder, jobs_dir=jobs_dir,
                   vector_index=vector_index,
                   min_semantic_score=float(os.getenv("BGE_MIN_SCORE", str(SEMANTIC_THRESHOLD))), text_sources=text_sources)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def configure_mysql(self, storage, mode: str):
        if mode not in {"fts5", "shadow", "mysql_ngram"}:
            raise ValueError("文字检索模式应为 fts5、shadow 或 mysql_ngram")
        if mode == "mysql_ngram" and storage is None:
            raise ValueError("文字 MySQL 索引需要配置 MySQL 存储")
        self.mysql_index = MySQLDialogueIndex(storage.connect) if mode != "fts5" and storage else None
        self.lexical_backend = "mysql_ngram" if mode == "mysql_ngram" else "fts5"

    def sync_mysql(self, episode_id: str | None = None):
        if self.mysql_index is None:
            return 0
        self.mysql_index.initialize()
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT * FROM dialogue_segment WHERE segment_key IS NULL").fetchall()
            db.executemany("UPDATE dialogue_segment SET segment_key = ? WHERE id = ?",
                           ((_segment_key(row["episode_id"], row), row["id"]) for row in rows))
            return self.mysql_index.sync(db, episode_id)

    def versions(self):
        with closing(self.connect()) as db:
            return dict(db.execute("SELECT episode_id, version FROM indexed_dialogue"))

    def prepare(self):
        if self.vector_index is not None:
            try:
                self.vector_index.initialize()
            except Exception:
                logger.exception("Milvus BGE 集合暂不可用，文字检索使用 FTS5")
                return False
        return True

    def is_current(self, version, semantic: bool):
        if self.vector_index is None or not semantic:
            return version == self.lexical_version or bool(version and version.startswith(self.lexical_version + ":"))
        return version == self.version

    def recover_subtitles(self, job_id: str, timeline: list[dict]) -> list[dict]:
        if self.jobs_dir is None or any(part.get("source") == "embedded_subtitle" for part in timeline):
            return timeline
        folder = self.jobs_dir / job_id / "output" / "subtitles"
        recovered = []
        for path in sorted(folder.glob("subtitle_stream_*.vtt")):
            stream = path.stem.removeprefix("subtitle_stream_")
            if stream.isdigit():
                recovered.extend(parse_subtitle_file(path, "embedded_subtitle", int(stream)))
        return timeline + recovered

    def _segments(self, timeline: list[dict]) -> list[dict]:
        if self.text_sources is not None:
            timeline = [cue for cue in timeline if cue.get("source") in self.text_sources]
        return dialogue_segments(timeline)

    def replace(self, episode_id: str, timeline: list[dict], *, semantic: bool = True, force: bool = False) -> bool:
        use_vectors = self.vector_index is not None and semantic
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            saved = db.execute("SELECT version FROM indexed_dialogue WHERE episode_id = ?", (episode_id,)).fetchone()
            previous = saved["version"] if saved else None
            if not force and self.is_current(previous, semantic):
                return True
            if not force and use_vectors and previous == self.legacy_version:
                try:
                    if self._migrate_legacy(db, episode_id):
                        self._set_version(db, episode_id, self.version)
                        return True
                except Exception:
                    db.rollback()
                    logger.exception("BGE 历史向量迁移失败，保留源向量与 FTS5")
                    return False

            segments = self._segments(self.recover_subtitles(episode_id, timeline))
            keys = [_segment_key(episode_id, item) for item in segments]
            version = self.lexical_version
            if use_vectors:
                try:
                    vectors = self.encoder.encode([item["search_text"] for item in segments]) if segments else ()
                    self.vector_index.replace(episode_id, keys, vectors)
                    version = self.version
                except Exception:
                    logger.exception("Milvus BGE 参考索引写入失败，保留 FTS5")
                    if previous == self.legacy_version:
                        return False
            db.execute("""
                DELETE FROM dialogue_fts WHERE rowid IN
                    (SELECT id FROM dialogue_segment WHERE episode_id = ?)
                """, (episode_id,))
            db.execute("DELETE FROM dialogue_segment WHERE episode_id = ?", (episode_id,))
            for item, key in zip(segments, keys):
                row = db.execute("""
                    INSERT INTO dialogue_segment (episode_id, start_s, end_s, source, text, normalized, segment_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (episode_id, *(item[field] for field in SEGMENT_FIELDS), key))
                db.execute("INSERT INTO dialogue_fts(rowid, normalized) VALUES (?, ?)",
                           (row.lastrowid, item["normalized"]))
            self._set_version(db, episode_id, version)
        return not use_vectors or version == self.version

    def _migrate_legacy(self, db, episode_id):
        import numpy as np

        rows = db.execute("SELECT * FROM dialogue_segment WHERE episode_id = ?", (episode_id,)).fetchall()
        if any(row["embedding"] is None or len(row["embedding"]) != 4 * self.encoder.dimensions for row in rows):
            return False
        vectors = [np.frombuffer(row["embedding"], dtype="<f4") for row in rows]
        if any(not np.isfinite(vector).all() or not vector.any() for vector in vectors):
            return False
        keys = [_segment_key(episode_id, row) for row in rows]
        self.vector_index.replace(episode_id, keys, vectors)
        db.executemany("UPDATE dialogue_segment SET segment_key = ?, embedding = NULL WHERE id = ?",
                       ((key, row["id"]) for key, row in zip(keys, rows)))
        return True

    @staticmethod
    def _set_version(db, episode_id, version):
        db.execute("""
            INSERT INTO indexed_dialogue VALUES (?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET version = excluded.version
            """, (episode_id, version))

    def find(self, timeline: list[dict], job_id: str, *, semantic: bool = True, mysql: bool = False,
             audit: dict | None = None):
        segments = self._segments(timeline)
        if not segments:
            return {}, "none", []
        warnings = []
        vectors = []
        cue_tokens = [_query_tokens(segment["normalized"]) for segment in segments]
        if self.vector_index is not None and semantic:
            try:
                vectors = list(self.encoder.encode([part["search_text"] for part in segments]))
            except Exception:
                logger.exception("BGE 待检文本编码失败")
                warnings.append("BGE 暂不可用，本次仅使用字面检索。")
        pairs = defaultdict(list)
        with closing(self.connect()) as db:
            db.execute("BEGIN")
            mysql_rows = None
            if mysql or audit is not None:
                try:
                    mysql_rows = self._mysql_candidates(db, cue_tokens, job_id)
                except Exception:
                    if audit is not None:
                        raise
                    logger.exception("MySQL ngram 暂不可用，回退到 FTS5")
                    warnings.append("MySQL ngram 暂不可用，字面检索使用 FTS5。")
            semantic_hits = {}
            if vectors:
                try:
                    semantic_hits = self._semantic_hits(db, vectors, job_id)
                except Exception:
                    logger.exception("BGE 向量检索失败")
                    warnings.append("BGE 暂不可用，本次仅使用字面检索。")
                    vectors = []
            primary = "mysql_ngram" if mysql_rows is not None and audit is None else "fts5"
            shadow_pairs = defaultdict(list)
            for number, (segment, tokens) in enumerate(zip(segments, cue_tokens)):
                semantic_matches = semantic_hits.get(number, {})
                if primary == "fts5":
                    rows = self._fts_candidates(db, tokens, job_id)
                else:
                    rows = mysql_rows[number]
                lexical = self._verify_candidates(rows, tokens, segment["normalized"], primary)
                _append_pairs(pairs, segment, lexical, semantic_matches)
                if audit is not None:
                    shadow_rows = mysql_rows[number]
                    shadow = self._verify_candidates(shadow_rows, tokens, segment["normalized"], "mysql_ngram")
                    audit.setdefault("cues", []).append({
                        "query": {key: segment[key] for key in ("start_s", "end_s", "source")},
                        "candidates": {
                            "fts5": [row["segment_key"] for row in rows],
                            "mysql_ngram": [row["segment_key"] for row in shadow_rows],
                        },
                        "lexical_matches": {
                            "fts5": sorted(candidate["row"]["segment_key"] for candidate in lexical.values()),
                            "mysql_ngram": sorted(candidate["row"]["segment_key"] for candidate in shadow.values()),
                        },
                    })
                    _append_pairs(shadow_pairs, segment, shadow, semantic_matches)
            if audit is not None:
                audit["mysql_pairs"] = shadow_pairs
        return pairs, primary + ("+bge" if vectors else ""), warnings

    def _fts_candidates(self, db, tokens, job_id: str):
        expression = " OR ".join(f'"{token}"' for token in tokens)
        version_pattern = self.lexical_version + ":%" if self.text_sources is not None else None
        return db.execute("""
            SELECT s.*
            FROM dialogue_fts JOIN dialogue_segment s ON s.id = dialogue_fts.rowid
            WHERE dialogue_fts MATCH ? AND s.episode_id != ? AND (? IS NULL OR EXISTS (
                SELECT 1 FROM indexed_dialogue i WHERE i.episode_id = s.episode_id
                    AND (i.version = ? OR i.version LIKE ?)
            )) ORDER BY rank LIMIT 48
            """, (expression, job_id, version_pattern, self.lexical_version, version_pattern)).fetchall()

    def _mysql_candidates(self, db, cue_tokens, job_id):
        with closing(self.mysql_index.connect()) as mysql:
            version = {"lexical_version": self.lexical_version} if self.text_sources is not None else {}
            candidate_keys = [self.mysql_index.candidates(mysql, tokens, job_id, **version) for tokens in cue_tokens]
        rows = {}
        for keys in batches(dict.fromkeys(key for group in candidate_keys for key in group), 256):
            placeholders = ",".join("?" for _ in keys)
            rows.update((row["segment_key"], row) for row in db.execute(f"""
                SELECT * FROM dialogue_segment WHERE segment_key IN ({placeholders}) AND episode_id != ?
                """, (*keys, job_id)))
        if any(key not in rows for group in candidate_keys for key in group):
            raise ValueError("MySQL 字幕候选与 SQLite 时间索引未同步")
        return [[rows[key] for key in group if self.text_sources is None or rows[key]["source"] in self.text_sources]
                for group in candidate_keys]

    @staticmethod
    def _verify_candidates(rows, tokens, normalized, label):
        matches = {}
        for row in rows:
            if sum(token in row["normalized"] for token in tokens) < min(3, len(tokens)):
                continue
            ratio = SequenceMatcher(None, normalized, row["normalized"], autojunk=False).ratio()
            if ratio >= LEXICAL_THRESHOLD:
                matches[row["id"]] = {"row": row, label: ratio}
        return matches

    def _semantic_hits(self, db, vectors, job_id: str):
        hits = list(self.vector_index.search(vectors, job_id, self.min_semantic_score))
        rows = {}
        for keys in batches(dict.fromkeys(key for _, key, _, _ in hits), 256):
            placeholders = ",".join("?" for _ in keys)
            rows.update((row["segment_key"], row) for row in db.execute(f"""
                SELECT s.id, s.segment_key, s.episode_id, s.start_s, s.end_s, s.source, s.text
                FROM dialogue_segment s JOIN indexed_dialogue i USING (episode_id)
                WHERE s.segment_key IN ({placeholders}) AND i.version = ? AND s.episode_id != ?
                """, (*keys, self.version, job_id)))
        nearest = defaultdict(dict)
        for number, key, episode_id, score in hits:
            row = rows.get(key)
            if row is not None and row["episode_id"] == episode_id:
                nearest[number][row["id"]] = (row, score)
        return nearest


def _query_tokens(normalized):
    tokens = list(dict.fromkeys(normalized[i:i + 3] for i in range(len(normalized) - 2)))
    return tokens[::max(1, (len(tokens) + 63) // 64)]


def _append_pairs(pairs, segment, lexical, semantic):
    candidates = dict(lexical)
    for row_id, (row, score) in semantic.items():
        candidates[row_id] = candidates.get(row_id, {"row": row}) | {"bge": score}
    for candidate in candidates.values():
        row = candidate["row"]
        fields = ("text", "source", "start_s", "end_s")
        scores = {key: round(value, 4) for key, value in candidate.items() if key != "row"}
        pairs[row["episode_id"]].append({
            "query": {key: segment[key] for key in fields},
            "reference": {key: row[key] for key in fields},
            "similarity": max(scores.values()), "retrieval": scores,
        })
