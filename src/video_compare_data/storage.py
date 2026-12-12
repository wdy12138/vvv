from __future__ import annotations

import json
import logging
import mimetypes
import os
import random
import time
import uuid
from contextlib import closing
from pathlib import Path

from .hls import remux_episode
from .utils import sha256_file

logger = logging.getLogger(__name__)
LOCAL_MEDIA_BUCKET = "@local"

HLS_SCHEMA = """CREATE TABLE IF NOT EXISTS reference_hls_sources (
    id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
    source_show_id VARCHAR(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
    episode_number VARCHAR(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL,
    hls_url TEXT NOT NULL,
    created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    UNIQUE (source_show_id, episode_number)
)"""

HLS_ASSET_JOIN = """
    FROM media_assets a
    LEFT JOIN video_episodes e ON e.public_id = a.public_id AND e.asset_id = a.id AND a.bucket = '@local'
    LEFT JOIN video_series s ON s.public_id = e.series_id
    LEFT JOIN reference_hls_sources h
        ON h.source_show_id = JSON_UNQUOTE(JSON_EXTRACT(s.metadata, '$.source_id')) COLLATE utf8mb4_bin
        AND h.episode_number = CONVERT(e.episode USING utf8mb4) COLLATE utf8mb4_bin
"""

SCHEMA = (
    HLS_SCHEMA,
    """CREATE TABLE IF NOT EXISTS video_series (
        id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        public_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL UNIQUE,
        title VARCHAR(150) NOT NULL, title_key VARCHAR(400) COLLATE utf8mb4_bin NOT NULL UNIQUE,
        metadata JSON NOT NULL, cover_job_id CHAR(32), cover_path VARCHAR(255),
        created_at VARCHAR(40), updated_at VARCHAR(40)
    )""",
    """CREATE TABLE IF NOT EXISTS media_assets (
        id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        public_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL UNIQUE,
        object_key VARCHAR(768) NOT NULL, object_version VARCHAR(255),
        bucket VARCHAR(63) NOT NULL, sha256 CHAR(64) CHARACTER SET ascii NOT NULL,
        filename VARCHAR(255) NOT NULL, playback_path VARCHAR(255) NOT NULL, size_bytes BIGINT UNSIGNED NOT NULL,
        duration_ms BIGINT UNSIGNED NOT NULL, width INT UNSIGNED, height INT UNSIGNED,
        video_codec VARCHAR(64), audio_tracks JSON NOT NULL, media_info JSON NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3)
    )""",
    """CREATE TABLE IF NOT EXISTS video_episodes (
        id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        public_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL UNIQUE,
        series_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
        asset_id BIGINT UNSIGNED, title VARCHAR(150) NOT NULL, episode VARCHAR(50) NOT NULL,
        filename VARCHAR(255) NOT NULL, duration_s DOUBLE NOT NULL, frame_count INT NOT NULL,
        text_count INT NOT NULL, thumbnail VARCHAR(255), features JSON NOT NULL,
        source_hash CHAR(64) CHARACTER SET ascii, sampling_fps DOUBLE, text_features JSON,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
        FOREIGN KEY (series_id) REFERENCES video_series(public_id),
        FOREIGN KEY (asset_id) REFERENCES media_assets(id)
    )""",
    """CREATE TABLE IF NOT EXISTS analysis_jobs (
        id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        public_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL UNIQUE,
        asset_id BIGINT UNSIGNED, status VARCHAR(16) NOT NULL,
        status_payload JSON NOT NULL, comparison_summary JSON,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
        FOREIGN KEY (asset_id) REFERENCES media_assets(id)
    )""",
    """CREATE TABLE IF NOT EXISTS comparison_hits (
        id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
        job_id BIGINT UNSIGNED NOT NULL, rank_order INT UNSIGNED NOT NULL,
        query_asset_id BIGINT UNSIGNED NOT NULL, reference_asset_id BIGINT UNSIGNED NOT NULL,
        query_start_ms BIGINT UNSIGNED NOT NULL, query_end_ms BIGINT UNSIGNED NOT NULL,
        reference_start_ms BIGINT UNSIGNED NOT NULL, reference_end_ms BIGINT UNSIGNED NOT NULL,
        score DOUBLE NOT NULL, evidence JSON NOT NULL,
        created_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
        updated_at DATETIME(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
        UNIQUE (job_id, rank_order),
        FOREIGN KEY (job_id) REFERENCES analysis_jobs(id),
        FOREIGN KEY (query_asset_id) REFERENCES media_assets(id),
        FOREIGN KEY (reference_asset_id) REFERENCES media_assets(id)
    )""",
    """CREATE TABLE IF NOT EXISTS visual_indexed_episode (
        index_key CHAR(64) CHARACTER SET ascii NOT NULL,
        episode_id CHAR(32) CHARACTER SET ascii COLLATE ascii_bin NOT NULL,
        PRIMARY KEY (index_key, episode_id)
    )""",
    """CREATE OR REPLACE VIEW library_series AS
        SELECT public_id AS id, title, title_key, metadata, cover_job_id, cover_path, created_at, updated_at
        FROM video_series""",
    """CREATE OR REPLACE VIEW reference_video AS
        SELECT public_id AS id, title, episode, filename, duration_s, frame_count, text_count,
               thumbnail, features, series_id, source_hash, sampling_fps, text_features
        FROM video_episodes""",
)


class MySQLConnection:
    dialect = "mysql"

    def __init__(self, connection):
        self.connection = connection

    def execute(self, sql, parameters=()):
        # The repository's SQL uses positional placeholders and DictCursor rows.
        cursor = self.connection.cursor()
        from pymysql.err import IntegrityError

        try:
            cursor.execute(sql.replace("?", "%s"), parameters)
        except IntegrityError as exc:
            raise StorageConflict(str(exc)) from exc
        return cursor

    def __enter__(self):
        return self

    def __exit__(self, error, *_):
        if error is None:
            self.connection.commit()
        else:
            self.connection.rollback()

    def close(self):
        self.connection.close()


class StorageConflict(Exception):
    pass


class RemoteStorage:
    def __init__(self, database: str, bucket: str):
        import boto3
        import pymysql
        from botocore.config import Config

        self.mysql = pymysql
        self.database = database
        self.bucket = bucket
        local_dir = os.getenv("LOCAL_MEDIA_DIR")
        self.local_media_dir = Path(local_dir).resolve() if local_dir else None
        self.s3 = boto3.client(
            "s3", endpoint_url=os.getenv("S3_ENDPOINT_URL"),
            region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            config=Config(s3={"addressing_style": os.getenv("S3_ADDRESSING_STYLE", "path")}),
        )

    @classmethod
    def from_env(cls):
        database, bucket = os.getenv("MYSQL_DATABASE"), os.getenv("S3_MEDIA_BUCKET")
        if database is None and bucket is None:
            return None
        if not database or not bucket:
            raise ValueError("MYSQL_DATABASE 与 S3_MEDIA_BUCKET 必须同时配置")
        return cls(database, bucket)

    def connect(self):
        mysql = self.mysql
        return MySQLConnection(mysql.connect(
            host=os.getenv("MYSQL_HOST", "127.0.0.1"), port=int(os.getenv("MYSQL_PORT", "3306")),
            user=os.environ["MYSQL_USER"], password=os.environ["MYSQL_PASSWORD"], database=self.database,
            cursorclass=mysql.cursors.DictCursor, charset="utf8mb4", connect_timeout=5,
            read_timeout=20, write_timeout=20,
        ))

    def initialize(self):
        self.s3.head_bucket(Bucket=self.bucket)
        with closing(self.connect()) as db, db:
            for statement in SCHEMA:
                db.execute(statement)

    def register_asset(self, public_id: str, path: Path, manifest: dict):
        existing = self.asset(public_id)
        digest = manifest["source"]["sha256"]
        if existing:
            if existing["sha256"] != digest:
                raise ValueError("同一媒体标识关联了不同文件")
            return existing["id"]

        key = f"videos/{public_id}/{digest}{path.suffix.lower()}"
        size = path.stat().st_size
        with path.open("rb") as handle:
            try:
                result = self.s3.put_object(
                    Bucket=self.bucket, Key=key, Body=handle, ContentLength=size,
                    ContentType=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                    Metadata={"sha256": digest}, IfNoneMatch="*",
                )
            except self.s3.exceptions.ClientError as exc:
                if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 412:
                    raise
                result = self.s3.head_object(Bucket=self.bucket, Key=key)
                if result["Metadata"].get("sha256") != digest:
                    raise ValueError("对象存储的文件版本与抽取记录不一致") from exc
        return self._record_asset(public_id, path, manifest, self.bucket, key, result.get("VersionId"), size)

    def register_local_asset(self, public_id: str, path: Path, manifest: dict):
        path = path.resolve(strict=True)
        if self.local_media_dir is None or not path.is_relative_to(self.local_media_dir):
            raise ValueError("原片必须位于 LOCAL_MEDIA_DIR 中")
        stat = path.stat()
        if not path.is_file() or stat.st_size != manifest["source"]["size_bytes"]:
            raise ValueError("原片大小与抽取记录不一致")
        key = path.relative_to(self.local_media_dir).as_posix()
        return self._record_asset(public_id, path, manifest, LOCAL_MEDIA_BUCKET, key, str(stat.st_mtime_ns), stat.st_size)

    def _record_asset(self, public_id, path, manifest, bucket, key, version, size):
        digest = manifest["source"]["sha256"]
        media = manifest["media"]
        video = media["video_streams"][0]
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO media_assets (public_id, object_key, object_version, bucket,
                    sha256, filename, playback_path, size_bytes, duration_ms, width, height, video_codec, audio_tracks, media_info)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON DUPLICATE KEY UPDATE id = id
                """, (public_id, key, version, bucket, digest, path.name,
                      f"/v1/media/{public_id}", size, round(1000 * media["duration_s"]), video.get("width"),
                      video.get("height"), video.get("codec_name"), json.dumps(media["audio_streams"]),
                      json.dumps(media)))
            row = db.execute("SELECT id, sha256 FROM media_assets WHERE public_id = ?", (public_id,)).fetchone()
            if row["sha256"] != digest:
                raise ValueError("同一媒体标识关联了不同文件")
            return row["id"]

    def asset(self, public_id: str):
        with closing(self.connect()) as db:
            return db.execute("SELECT a.*, h.hls_url " + HLS_ASSET_JOIN + " WHERE a.public_id = ?", (public_id,)).fetchone()

    def import_reference_streams(self, streams: list[tuple[str, str, str]]) -> dict:
        with closing(self.connect()) as db, db:
            db.execute(HLS_SCHEMA)
            with db.connection.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO reference_hls_sources (source_show_id, episode_number, hls_url)
                    VALUES (%s, %s, %s) AS incoming ON DUPLICATE KEY UPDATE hls_url = incoming.hls_url
                    """, streams)
            matched = db.execute("SELECT COUNT(h.id) AS matched, COUNT(e.id) AS local " + HLS_ASSET_JOIN).fetchone()
        return {"imported": len(streams), "matched_local_episodes": matched["matched"],
                "local_episodes_without_stream": matched["local"] - matched["matched"]}

    def object_parameters(self, asset):
        parameters = {"Bucket": asset["bucket"], "Key": asset["object_key"]}
        if asset["object_version"]:
            parameters["VersionId"] = asset["object_version"]
        return parameters

    def local_asset_path(self, asset) -> Path | None:
        if asset["bucket"] != LOCAL_MEDIA_BUCKET:
            return None
        root = self.local_media_dir
        if root is not None:
            path = (root / asset["object_key"]).resolve()
            if path.is_relative_to(root) and path.is_file():
                stat = path.stat()
                if stat.st_size == asset["size_bytes"] and str(stat.st_mtime_ns) == asset["object_version"]:
                    return path
        raise FileNotFoundError("原片不可用或文件已变更")

    def materialize(self, asset, directory: Path, *, prefer_hls: bool = False):
        if prefer_hls and (url := asset.get("hls_url")):
            directory.mkdir(parents=True, exist_ok=True)
            result = directory / (Path(asset["filename"]).stem + ".mp4")
            if not result.is_file():
                temporary = directory / f".{uuid.uuid4().hex}.mp4"
                try:
                    remux_episode(url, temporary, timeout_s=60)
                    temporary.replace(result)
                finally:
                    temporary.unlink(missing_ok=True)
            return result
        local = self.local_asset_path(asset)
        if local is not None:
            return local
        directory.mkdir(parents=True, exist_ok=True)
        result = directory / Path(asset["filename"]).name
        if not result.is_file():
            temporary = directory / f".{uuid.uuid4().hex}.part"
            try:
                response = self.s3.get_object(**self.object_parameters(asset))
                with closing(response["Body"]) as body, temporary.open("wb") as target:
                    for chunk in body.iter_chunks(1024 * 1024):
                        target.write(chunk)
                if temporary.stat().st_size != asset["size_bytes"]:
                    raise OSError("对象存储返回的视频大小与媒体记录不符")
                temporary.replace(result)
            finally:
                temporary.unlink(missing_ok=True)
        return result

    def materialize_job(self, job: Path, directory: Path | None = None, *, prefer_hls: bool = False):
        asset = self.asset(job.name)
        if asset is None:
            return None
        return self.materialize(asset, directory if directory is not None else job / "media-cache", prefer_hls=prefer_hls)

    def save_job(self, status: dict):
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO analysis_jobs (public_id, status, status_payload, asset_id)
                VALUES (?, ?, ?, (SELECT id FROM media_assets WHERE public_id = ?))
                ON DUPLICATE KEY UPDATE status = ?, status_payload = ?,
                    asset_id = COALESCE((SELECT id FROM media_assets WHERE public_id = ?), asset_id)
                """, (status["job_id"], status["status"], json.dumps(status, ensure_ascii=False),
                      status["job_id"], status["status"], json.dumps(status, ensure_ascii=False), status["job_id"]))

    def get_job(self, job_id):
        with closing(self.connect()) as db:
            row = db.execute("SELECT status_payload FROM analysis_jobs WHERE public_id = ?", (job_id,)).fetchone()
        return json.loads(row["status_payload"]) if row else None

    def save_comparison(self, job_id: str, report: dict):
        for attempt in range(3):
            try:
                return self._save_comparison_once(job_id, report)
            except self.mysql.err.OperationalError as exc:
                if not exc.args or exc.args[0] != 1213 or attempt == 2:
                    raise
                logger.warning("查重结果写入发生死锁，重试事务 job=%s retry=%d", job_id, attempt + 1)
                time.sleep(random.uniform(0.02, 0.05) * (2 ** attempt))

    def _save_comparison_once(self, job_id: str, report: dict):
        with closing(self.connect()) as db, db:
            job = db.execute(
                """SELECT id, asset_id, comparison_summary IS NOT NULL AS has_report
                   FROM analysis_jobs WHERE public_id = ? FOR UPDATE""", (job_id,)
            ).fetchone()
            if not job or not job["asset_id"]:
                raise ValueError("待检任务缺少媒体资产")
            # Summary and hits commit together. A first write must not gap-lock the empty index range.
            if job["has_report"]:
                db.execute("DELETE FROM comparison_hits WHERE job_id = ?", (job["id"],))
            for rank, hit in enumerate(report["hits"]):
                ref = db.execute("SELECT id FROM media_assets WHERE public_id = ?",
                                 (hit["reference_video"]["id"],)).fetchone()
                if not ref:
                    raise ValueError("库内命中缺少媒体资产")
                times = tuple(round(1000 * hit[side][key]) for side in ("query", "reference")
                              for key in ("start_s", "end_s"))
                db.execute("""
                    INSERT INTO comparison_hits (job_id, rank_order, query_asset_id, reference_asset_id,
                        query_start_ms, query_end_ms, reference_start_ms, reference_end_ms, score, evidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (job["id"], rank, job["asset_id"], ref["id"], *times,
                          hit["score"], json.dumps(hit, ensure_ascii=False)))
            summary = {key: value for key, value in report.items() if key != "hits"}
            db.execute("UPDATE analysis_jobs SET comparison_summary = ? WHERE id = ?",
                       (json.dumps(summary, ensure_ascii=False), job["id"]))

    def get_comparison(self, job_id: str):
        with closing(self.connect()) as db:
            job = db.execute("SELECT id, comparison_summary FROM analysis_jobs WHERE public_id = ?", (job_id,)).fetchone()
            if not job or not job["comparison_summary"]:
                return None
            hits = db.execute("SELECT evidence FROM comparison_hits WHERE job_id = ? ORDER BY rank_order",
                              (job["id"],)).fetchall()
            return json.loads(job["comparison_summary"]) | {"hits": [json.loads(hit["evidence"]) for hit in hits]}

    def migrate(self, library, jobs: Path):
        self.initialize()
        statuses = []
        for status_path in sorted(jobs.glob("*/status.json")):
            if len(status_path.parent.name) != 32:
                continue
            item = json.loads(status_path.read_text())
            if item["status"] in {"queued", "running"}:
                raise ValueError("迁移前需要等待现有视频任务完成")
            statuses.append((status_path.parent, item | {"job_id": status_path.parent.name}))

        assets = {}
        for root, item in statuses:
            manifest_path = root / "output" / "manifest.json"
            if item["status"] == "completed" and manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text())
                original = root / "input" / Path(manifest["source"]["filename"]).name
                if self.asset(root.name) is None and sha256_file(original) != manifest["source"]["sha256"]:
                    raise ValueError(f"旧原片与该任务抽取时的版本不一致：{root.name}")
                assets[root.name] = self.register_asset(root.name, original, manifest)
            if self.get_job(root.name) is None:
                self.save_job(item)

        with closing(library.connect()) as source, closing(self.connect()) as target, target:
            for row in source.execute("SELECT * FROM library_series"):
                target.execute("""
                    INSERT INTO video_series (public_id, title, title_key, metadata, cover_job_id, cover_path,
                                              created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON DUPLICATE KEY UPDATE id = id
                    """, tuple(row[key] for key in ("id", "title", "title_key", "metadata", "cover_job_id",
                                                     "cover_path", "created_at", "updated_at")))
            for row in source.execute("SELECT * FROM reference_video"):
                asset_id = assets.get(row["id"])
                if asset_id is None:
                    raise ValueError(f"旧分集缺少可迁移原片：{row['id']}")
                target.execute("""
                    INSERT INTO video_episodes (public_id, series_id, asset_id, title, episode, filename,
                        duration_s, frame_count, text_count, thumbnail, features, source_hash, sampling_fps, text_features)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON DUPLICATE KEY UPDATE id = id
                    """, (row["id"], row["series_id"], asset_id, *(row[key] for key in (
                        "title", "episode", "filename", "duration_s", "frame_count", "text_count", "thumbnail",
                        "features", "source_hash", "sampling_fps", "text_features"))))
        for root, _ in statuses:
            path = root / "output" / "comparison.json"
            if path.is_file() and self.get_comparison(root.name) is None:
                self.save_comparison(root.name, json.loads(path.read_text()))
        return {"jobs": len(statuses), "media_assets": len(assets), "reference_episodes": len(library.list())}
