from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from .vector_search import MilvusFrameIndex


def backfill_isc21(index: MilvusFrameIndex, reference_db: Path, storage=None) -> int:
    if storage is None and not reference_db.is_file():
        raise ValueError(f"找不到现有参考库 {reference_db}")
    if storage is not None:
        index.resolve_source = storage.materialize_job

    def connect():
        if storage is not None:
            return storage.connect()
        db = sqlite3.connect(reference_db, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    index.initialize(isc21_only=True)
    key = index.isc21_key
    encoder = index.isc21_encoder
    missing = """
        NOT EXISTS (SELECT 1 FROM visual_indexed_episode i WHERE i.index_key = ? AND i.episode_id = r.id)
    """
    asset = ", e.asset_id" if storage is not None else ""
    join = " JOIN video_episodes e ON e.public_id = r.id" if storage is not None else ""
    insert = "INSERT IGNORE" if storage is not None else "INSERT OR IGNORE"

    def decode(episode_id):
        with closing(connect()) as db:
            row = db.execute(
                f"SELECT r.filename, r.features{asset} FROM reference_video r{join} WHERE r.id = ? AND {missing}",
                (episode_id, key),
            ).fetchone()
        if row is None:
            return None
        payload = json.loads(row["features"])
        expected = len(payload["frames"][::encoder.frame_stride])
        decoded = index.decode_reference(encoder, episode_id, row["filename"], payload)
        if not expected or len(decoded.timestamps) != expected:
            raise RuntimeError(f"分集 {episode_id} 的 ISC21 抽帧数不符，预期 {expected}，实际 {len(decoded.timestamps)}")
        asset_id = row["asset_id"] if storage is not None else None
        return row["filename"], payload, decoded, asset_id, expected

    indexed = 0
    with closing(index.client), closing(connect()) as db:
        if key in index.created_keys:
            with db:
                db.execute("DELETE FROM visual_indexed_episode WHERE index_key = ?", (key,))
        ids = [row["id"] for row in db.execute(
            f"SELECT r.id FROM reference_video r WHERE r.frame_count > 0 AND {missing} ORDER BY r.id", (key,),
        )]
        if not ids:
            return 0
        # Keep only the current and next decoded episode in memory while inference stays serial.
        with ThreadPoolExecutor(max_workers=1) as decoder:
            pending = iter(ids)
            prepared = decoder.submit(decode, next(pending))
            for episode_id in ids:
                episode = prepared.result()
                next_id = next(pending, None)
                if next_id is not None:
                    prepared = decoder.submit(decode, next_id)
                if episode is None:
                    continue
                filename, payload, decoded, asset_id, expected = episode
                count = index.add_isc21_embeddings(episode_id, filename, payload, asset_id=asset_id, decoded=decoded)
                if count != expected:
                    raise RuntimeError(f"分集 {episode_id} 的 ISC21 向量数不符，预期 {expected}，实际 {count}")
                with db:
                    saved = db.execute(f"{insert} INTO visual_indexed_episode VALUES (?, ?)", (key, episode_id))
                    indexed += saved.rowcount
        if indexed:
            index.client.flush(index.isc21_name, timeout=60)
    return indexed
