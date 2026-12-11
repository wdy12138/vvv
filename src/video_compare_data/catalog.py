from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from .utils import now_iso

PARAMETERS = (
    ("source_app", "来源小程序"), ("company", "公司主体"), ("registration_no", "备案文号"),
    ("content_id", "内容编号"), ("series_type", "剧集类型"), ("media_id", "媒资编号"),
    ("playback_license", "播放授权标记"), ("aliases", "其他剧名"), ("dynamic_id", "动态编号"),
    ("message_id", "消息编号"), ("chart_name", "榜单名称"), ("chart_rank", "排名"),
    ("series_code", "剧集编号"), ("source_id", "来源标识"), ("guid", "完整资料标识（GUID）"),
    ("first_published_at", "首次发布时间"),
)
TEXT_FIELDS = {"description", "era", "popularity", *(key for key, _ in PARAMETERS)}
SHANGHAI = timezone(timedelta(hours=8))
PAGE_SIZE = 30


def title_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def clean_metadata(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("作品资料必须是对象")
    cleaned = {}
    for key, value in data.items():
        if key in {"actors", "genres"}:
            if isinstance(value, str):
                value = re.split(r"[,，、\n]+", value)
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError("演员和题材应为文字列表")
            items = list(dict.fromkeys(item.strip() for item in value if item.strip()))
            if len(items) > 30 or any(len(item) > 80 for item in items):
                raise ValueError("演员和题材最多 30 项，每项最多 80 字")
            cleaned[key] = items
        elif key in {"total_episodes", "current_episodes"}:
            minimum = 0 if key == "current_episodes" else 1
            if value in ("", None):
                cleaned[key] = None
            elif re.fullmatch(r"[0-9]{1,6}", str(value)) and minimum <= int(value) <= 100_000:
                cleaned[key] = int(value)
            else:
                raise ValueError("集数格式无效")
        elif key == "completion_status":
            if value not in (None, "", "ongoing", "completed"):
                raise ValueError("完结状态应为连载中、已完结或未标注")
            cleaned[key] = value or None
        elif key in TEXT_FIELDS:
            if not isinstance(value, str) or len(value) > (5000 if key == "description" else 300):
                raise ValueError("作品资料字段过长或格式不正确")
            cleaned[key] = value.strip()
    return cleaned


def initialize_catalog(db: sqlite3.Connection) -> None:
    db.execute("BEGIN IMMEDIATE")
    db.execute("""
        CREATE TABLE IF NOT EXISTS library_series (
            id TEXT PRIMARY KEY, title TEXT NOT NULL, title_key TEXT NOT NULL UNIQUE,
            metadata TEXT NOT NULL DEFAULT '{}', cover_job_id TEXT, cover_path TEXT,
            created_at TEXT, updated_at TEXT
        )
    """)
    if "series_id" not in {row["name"] for row in db.execute("PRAGMA table_info(reference_video)")}:
        db.execute("ALTER TABLE reference_video ADD COLUMN series_id TEXT REFERENCES library_series(id)")
    for row in db.execute("SELECT id, title FROM reference_video WHERE series_id IS NULL").fetchall():
        series_id = upsert_series(db, row["title"], {}, timestamp=None)
        db.execute("UPDATE reference_video SET series_id = ? WHERE id = ?", (series_id, row["id"]))
    db.execute("CREATE INDEX IF NOT EXISTS reference_series_idx ON reference_video(series_id)")


def upsert_series(
    db: sqlite3.Connection, title: str, metadata: dict, *,
    cover: tuple[str, str] | None = None, timestamp: str | None,
) -> str:
    key = title_key(title)
    mysql = getattr(db, "dialect", None) == "mysql"
    if mysql:
        db.execute(
            "INSERT INTO video_series (public_id,title,title_key,metadata,created_at,updated_at) "
            "VALUES (?,?,?,JSON_OBJECT(),?,?) ON DUPLICATE KEY UPDATE id = id",
            (uuid4().hex, title, key, timestamp, timestamp),
        )
    else:
        db.execute(
            "INSERT INTO library_series (id,title,title_key,created_at,updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(title_key) DO NOTHING",
            (uuid4().hex, title, key, timestamp, timestamp),
        )
    lock = " FOR UPDATE" if mysql else ""
    item = db.execute("SELECT id, metadata FROM library_series WHERE title_key = ?" + lock, (key,)).fetchone()
    if timestamp:
        values = json.loads(item["metadata"]) | {
            name: value for name, value in metadata.items() if value not in (None, "", [])
        }
        db.execute(
            "UPDATE library_series SET metadata = ?, updated_at = ?, "
            "cover_job_id = COALESCE(?, cover_job_id), cover_path = COALESCE(?, cover_path) WHERE id = ?",
            (json.dumps(values, ensure_ascii=False), timestamp, *(cover or (None, None)), item["id"]),
        )
    return item["id"]


def set_missing_series_cover(db, series_id: str, job_id: str, filename: str) -> bool:
    return db.execute(
        "UPDATE library_series SET cover_job_id = ?, cover_path = ? "
        "WHERE id = ? AND (cover_path IS NULL OR cover_path = '')",
        (job_id, filename, series_id),
    ).rowcount == 1


def _episode_order(item: dict) -> tuple:
    digits = re.search(r"[0-9]+", unicodedata.normalize("NFKC", item["episode"]))
    return (digits is None, int(digits[0]) if digits else 0, item["episode"], item["id"])


def _catalog_rows(db: sqlite3.Connection) -> list[dict]:
    return [dict(row) for row in db.execute("""
        SELECT series.*, COALESCE(indexed.episodes, 0) AS indexed_episodes, indexed.thumbnail_job
        FROM library_series AS series LEFT JOIN (
            SELECT series_id, COUNT(*) AS episodes,
                   MIN(CASE WHEN thumbnail IS NOT NULL THEN id END) AS thumbnail_job
            FROM reference_video GROUP BY series_id
        ) AS indexed ON indexed.series_id = series.id
    """)]


def _summary(db: sqlite3.Connection, row: dict) -> dict:
    data = {key: row[key] for key in ("id", "title", "created_at", "updated_at", "indexed_episodes")}
    data["metadata"] = json.loads(row["metadata"])
    path, job = row["cover_path"], row["cover_job_id"]
    if not path and row["thumbnail_job"]:
        job = row["thumbnail_job"]
        path = db.execute("SELECT thumbnail FROM reference_video WHERE id = ?", (job,)).fetchone()["thumbnail"]
    data["cover"] = {"job_id": job, "path": path} if path else None
    return data


def search_catalog(db: sqlite3.Connection, query: str, page: int) -> dict:
    terms = list(dict.fromkeys(title_key(query).split()))
    rows = _catalog_rows(db)
    yesterday = (datetime.now(SHANGHAI).date() - timedelta(days=1)).isoformat()
    yesterday_count = 0
    ranked = []
    for row in rows:
        if row["created_at"]:
            day = datetime.fromisoformat(row["created_at"].replace("Z", "+00:00")).astimezone(SHANGHAI).date()
            yesterday_count += day.isoformat() == yesterday
        data = json.loads(row["metadata"])
        fields = [
            (row["title_key"], 8),
            (title_key(" ".join(data.get("actors", []))), 4),
            (title_key(data.get("description", "")), 1),
        ]
        hits = [max((weight for field, weight in fields if term in field), default=0) for term in terms]
        if all(hits):
            ranked.append((sum(hits), row))
    ranked.sort(key=lambda entry: (entry[0], entry[1]["updated_at"] or "", entry[1]["id"]), reverse=True)
    pages = max(1, (len(ranked) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(page, pages)
    start = (page - 1) * PAGE_SIZE
    return {
        "items": [_summary(db, row) for _, row in ranked[start:start + PAGE_SIZE]],
        "total": len(ranked), "page": page, "page_size": PAGE_SIZE, "pages": pages,
        "stats": {"series": len(rows), "yesterday": yesterday_count},
    }


def get_series(db: sqlite3.Connection, series_id: str) -> dict | None:
    row = db.execute("SELECT * FROM library_series WHERE id = ?", (series_id,)).fetchone()
    if not row:
        return None
    episodes = [dict(item) for item in db.execute("""
        SELECT id, episode, filename, duration_s, thumbnail, frame_count, text_count
        FROM reference_video WHERE series_id = ?
    """, (series_id,))]
    episodes.sort(key=_episode_order)
    cover_episode = next((item for item in episodes if item["thumbnail"]), None)
    columns = dict(row) | {"indexed_episodes": len(episodes), "thumbnail_job": cover_episode["id"] if cover_episode else None}
    return _summary(db, columns) | {"episodes": episodes}


def update_series(
    db: sqlite3.Connection, series_id: str, metadata: dict, *,
    title: str | None = None, cover_path: str | None = None,
    cover_job_id: str | None = None, touch: bool = False,
) -> bool:
    mysql = getattr(db, "dialect", None) == "mysql"
    if not mysql:
        db.execute("BEGIN IMMEDIATE")
    lock = " FOR UPDATE" if mysql else ""
    item = db.execute("SELECT metadata FROM library_series WHERE id = ?" + lock, (series_id,)).fetchone()
    if not item:
        return False
    if title is not None:
        title = title.strip()
        if not title or len(title) > 150:
            raise ValueError("剧名不能为空且最多 150 字")
        db.execute("UPDATE library_series SET title = ?, title_key = ? WHERE id = ?",
                   (title, title_key(title), series_id))
        db.execute("UPDATE reference_video SET title = ? WHERE series_id = ?", (title, series_id))
    if cover_path is not None:
        db.execute("UPDATE library_series SET cover_job_id = ?, cover_path = ? WHERE id = ?",
                   (cover_job_id, cover_path, series_id))
    if touch or metadata or title is not None or cover_path is not None:
        updated = json.loads(item["metadata"]) | metadata
        db.execute("UPDATE library_series SET metadata = ?, updated_at = ? WHERE id = ?",
                   (json.dumps(updated, ensure_ascii=False), now_iso(), series_id))
    return True
