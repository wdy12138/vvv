from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import mimetypes
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
from contextlib import asynccontextmanager, closing
from pathlib import Path
from urllib.parse import quote
from zipfile import ZIP_STORED, ZipFile

from .catalog import PARAMETERS, clean_metadata, get_series, search_catalog, title_key, update_series
from .comparison import ReferenceLibrary
from .config import AnalysisConfig, ServiceConfig, load_config
from .errors import VideoDataError
from .ffmpeg_service import FFmpegService
from .hls import hls_input_options
from .pipeline import VideoAnalysisPipeline
from .storage import RemoteStorage, StorageConflict
from .utils import atomic_write_json, ensure_tool, now_iso, run_command
from .vector_search import MilvusFrameIndex
from .vision_ocr import vision_ocr_available


logger = logging.getLogger(__name__)

try:  # Optional so the dependency-free CLI stays importable.
    from fastapi import Body, BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, status
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from starlette.background import BackgroundTask
except ImportError:  # pragma: no cover - exercised only without the API extra
    BackgroundTasks = FastAPI = File = Form = HTTPException = UploadFile = status = None  # type: ignore[assignment]
    FileResponse = JSONResponse = None  # type: ignore[assignment]
    StaticFiles = None  # type: ignore[assignment]


def _safe_filename(filename: str | None) -> str:
    name = Path(filename or "upload.mp4").name
    name = re.sub(r"[^0-9A-Za-z._\-\u3400-\u9fff]+", "_", name).strip("._")
    return name[:180] or "upload.mp4"


def _run_job(
    video_path: Path, output_dir: Path, status_path: Path, job_id: str,
    library: ReferenceLibrary, reference: tuple[str | None, str, dict, str | None, str | None] | None,
    *, upload_workspace: tempfile.TemporaryDirectory | None = None,
) -> None:
    started = time.perf_counter()
    metadata = {"job_id": job_id, "filename": video_path.name, "kind": "reference" if reference else "query"}
    storage = library.storage

    def update(values):
        record = metadata | values | {"updated_at": now_iso()}
        atomic_write_json(status_path, record)
        if storage is not None:
            storage.save_job(record)

    try:
        update({"status": "running", "stage": "extracting"})
        warnings = []
        analysis = AnalysisConfig.visual_only_from_env()
        manifest = VideoAnalysisPipeline(analysis).analyze(
            video_path, output_dir, job_id=job_id
        )
        asset_id = storage.register_asset(job_id, video_path, manifest) if storage is not None else None
        stage = "indexing" if reference else "comparing"
        update({"status": "running", "stage": stage})
        if reference:
            title, episode, details, cover_path, series_id = reference
            try:
                library.add(job_id, title, episode, manifest, details, cover_path, series_id=series_id, asset_id=asset_id)
            except (sqlite3.IntegrityError, StorageConflict) as exc:
                raise ValueError("剧名已被另一部短剧使用，或本次分集已入库") from exc
            try:
                library.sync_index(job_id)
            except Exception:
                logger.exception("分集已入库，Milvus 索引等待重试")
                warnings.append("分集已入库，Milvus 索引等待重试。")
        else:
            report = _compare_with_timing(library, manifest, job_id, video_path=video_path)
            warnings.extend(report["warnings"])
            _store_comparison(storage, output_dir, job_id, report)
            metadata["processing_s"] = round(time.perf_counter() - started, 3)
        update({"status": "completed", "manifest": "output/manifest.json",
                "warning_count": len(manifest.get("warnings", [])) + len(warnings), "warnings": warnings})
        if storage is not None and upload_workspace is None:
            try:
                video_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("无法清理本次上传的临时原文件 %s", job_id)
    except Exception as exc:
        logger.exception("任务 %s 处理失败", job_id)
        try:
            update({"status": "failed", "error": str(exc)})
        except Exception:
            logger.exception("任务 %s 失败状态写入数据库失败", job_id)
    finally:
        if upload_workspace is not None:
            upload_workspace.cleanup()


def _extraction_timing(manifest: dict) -> dict:
    return {
        "extraction": manifest.get("timings", {}),
        "asr_status": manifest.get("asr", {}).get("status"),
        "ocr_status": manifest.get("ocr", {}).get("status"),
    }


def _compare_with_timing(
    library: ReferenceLibrary, manifest: dict, job_id: str, *,
    video_path: Path | None = None, recheck: bool = False,
) -> dict:
    started = time.perf_counter()
    report = library.compare(manifest, job_id, video_path=video_path, visual_only=True)
    report["timing"] = _extraction_timing(manifest) | {
        "comparison_s": round(time.perf_counter() - started, 3),
        "recheck": recheck,
    }
    return report


def _store_comparison(storage, output_dir: Path, job_id: str, report: dict):
    for hit in report["hits"]:
        hit["query"]["media_url"] = f"/v1/media/{job_id}"
        hit["reference"]["media_url"] = f"/v1/media/{hit['reference_video']['id']}"
    if storage is None:
        atomic_write_json(output_dir / "comparison.json", report)
    else:
        storage.save_comparison(job_id, report)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


async def _read_cover(upload: UploadFile) -> tuple[bytes, str]:
    try:
        data = await upload.read(5 * 1024 * 1024 + 1)
    finally:
        await upload.close()
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="封面不能超过 5 MiB")
    if data.startswith(b"\xff\xd8\xff"):
        return data, "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data, "png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return data, "webp"
    raise HTTPException(status_code=422, detail="封面需要是 JPEG、PNG 或 WebP 图片")


def _preview_clip(source: Path | str, cache: Path, start_s: float, frames: int, *,
                  full_video: bool = False, rate: float = 1) -> Path:
    key = hashlib.sha256(f"{source}:{start_s:.3f}:{frames}:{rate}".encode()).hexdigest()[:24]
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / f"{key}.mp4"
    if output.is_file():
        return output
    work = cache / f".{uuid.uuid4().hex}.mp4"
    config = AnalysisConfig.from_env()
    try:
        video_filter = "fps=25,scale=w='min(960,trunc(iw/2)*2)':h=-2"
        speed_filters = []
        if rate != 1:
            video_filter = f"setpts=PTS/{rate}," + video_filter
            speed_filters = ["-af", f"atempo={rate}"]
        run_command([
            ensure_tool(config.ffmpeg_command), "-hide_banner", "-loglevel", "error", "-nostdin",
            *(hls_input_options() if isinstance(source, str) else []),
            "-ss", f"{start_s:.3f}", "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", video_filter, *speed_filters,
            "-t", f"{frames / 25:.3f}", "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-movflags", "+faststart", str(work),
        ], timeout_s=config.command_timeout_s if full_video else min(config.command_timeout_s, 180))
        os.replace(work, output)
    finally:
        work.unlink(missing_ok=True)
    return output


def create_app():
    if FastAPI is None:  # pragma: no cover - depends on optional extra
        raise RuntimeError("API dependencies are missing; install with: pip install -e '.[api]'")

    load_config()
    service = ServiceConfig.from_env()
    service.jobs_dir.mkdir(parents=True, exist_ok=True)
    library_path = Path(os.getenv("REFERENCE_DB", str(service.jobs_dir.parent / "reference-library.sqlite3")))
    storage = RemoteStorage.from_env()
    upload_scratch_dir = service.jobs_scratch_dir if storage is not None else None
    if upload_scratch_dir is not None:
        upload_scratch_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = MilvusFrameIndex.from_env(service.jobs_dir, asset_locations=storage is not None)
    library = ReferenceLibrary(library_path, index, storage=storage, prefer_hls=True)
    series_covers = library_path.parent / "series-covers"

    @asynccontextmanager
    async def lifespan(_app):
        try:
            import cv2
        except ImportError:
            pass
        else:
            # Requests already run concurrently. Avoid starting a full CPU pool for each small frame.
            cv2.setNumThreads(min(2, cv2.getNumThreads()))
        try:
            if index is not None:
                indexed = await asyncio.to_thread(library.prepare_binary_index)
                logging.getLogger("uvicorn.error").info("dHash 索引启动检查完成，补齐 %d 集", indexed)
        except Exception:
            logger.warning("服务启动时未完成 dHash 索引检查，查重时将重试", exc_info=True)
        yield

    app = FastAPI(
        title="Video Comparison Data Service",
        version="0.1.0",
        description="Visual fingerprinting and video-to-video comparison.",
        lifespan=lifespan,
    )
    web_dir = Path(__file__).with_name("web")
    app.mount("/console-assets", StaticFiles(directory=web_dir), name="console-assets")

    @app.get("/", include_in_schema=False)
    def console():
        return FileResponse(web_dir / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/extraction", include_in_schema=False)
    def extraction():
        return FileResponse(web_dir / "extraction.html", headers={"Cache-Control": "no-cache"})

    @app.get("/healthz")
    def healthz():
        analysis = AnalysisConfig.visual_only_from_env()
        return {
            "status": "ok",
            "query_text_defaults": {"ocr": False, "asr": False},
            "reference_text_defaults": {"ocr": False, "asr": False},
            "asr_backend": analysis.asr_backend,
            "asr_policy": analysis.asr_policy,
            "ocr_backend": analysis.ocr_backend,
            "ocr_vision_workers": analysis.ocr_vision_workers if analysis.ocr_backend == "vision" else None,
            "ocr_model": analysis.bailian_ocr_model if analysis.ocr_backend == "bailian" else None,
            "keep_frames": analysis.keep_frames,
            "reference_bgm_auto_configured": analysis.asr_auto_bgm,
            "visual_search_configured": "milvus" if library.vector_index else "sqlite",
            "sscd_configured": bool(index and index.model_path),
            "isc21_configured": bool(index and index.isc21_model_path),
            "text_search_configured": "none",
            "mysql_ngram_configured": False,
            "bge_model": None,
            "bge_vector_store_configured": None,
            "business_storage": "mysql" if storage else "sqlite",
            "media_storage": "s3" if storage else "local",
            "tools": {
                "ffmpeg": shutil.which(analysis.ffmpeg_command) is not None,
                "ffprobe": shutil.which(analysis.ffprobe_command) is not None,
                "whisper": analysis.asr_backend != "none" and shutil.which(analysis.asr_command) is not None,
                "vision_ocr": analysis.ocr_backend == "vision" and vision_ocr_available(),
            },
        }

    @app.post("/v1/jobs", status_code=status.HTTP_202_ACCEPTED)
    async def create_job(
        background_tasks: BackgroundTasks, video: UploadFile = File(...),
        library_title: str | None = Form(None, max_length=150),
        library_episode: str = Form("", max_length=50),
        library_metadata: str = Form("{}", max_length=18000),
        library_cover: UploadFile | None = File(None),
        library_series_id: str | None = Form(None, pattern=r"^[0-9a-f]{32}$"),
    ):
        title = library_title.strip() if library_title is not None else None
        if title == "":
            raise HTTPException(status_code=422, detail="请填写参考视频标题")
        try:
            details = clean_metadata(json.loads(library_metadata))
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="作品资料无效：" + str(exc)) from exc
        if library_series_id:
            with closing(library.connect()) as db:
                if db.execute("SELECT 1 FROM library_series WHERE id = ?", (library_series_id,)).fetchone() is None:
                    raise HTTPException(status_code=404, detail="未找到该短剧")
                if title and db.execute(
                    "SELECT 1 FROM library_series WHERE title_key = ? AND id != ?",
                    (title_key(title), library_series_id),
                ).fetchone():
                    raise HTTPException(status_code=409, detail="该剧名已存在，请使用其他剧名")
        if not (title or library_series_id) and (details or library_cover):
            raise HTTPException(status_code=422, detail="添加作品资料时请填写剧名")
        job_id = uuid.uuid4().hex
        job_root = (service.jobs_dir / job_id).resolve()
        output_dir = job_root / "output"
        filename = _safe_filename(video.filename)
        size = 0
        cover_path = None
        upload_workspace = None
        job_root.mkdir()
        try:
            try:
                if upload_scratch_dir is not None:
                    upload_workspace = tempfile.TemporaryDirectory(
                        dir=upload_scratch_dir, prefix=f"{job_id}-", ignore_cleanup_errors=True,
                    )
                    input_dir = Path(upload_workspace.name)
                else:
                    input_dir = job_root / "input"
                    input_dir.mkdir()
                video_path = input_dir / filename
                if library_cover:
                    cover_bytes, suffix = await _read_cover(library_cover)
                    cover_path = f"series-cover.{suffix}"
                    output_dir.mkdir(exist_ok=True)
                    (output_dir / cover_path).write_bytes(cover_bytes)
                with video_path.open("wb") as handle:
                    while chunk := await video.read(1024 * 1024):
                        size += len(chunk)
                        if size > service.max_upload_bytes:
                            raise HTTPException(
                                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                detail=f"upload exceeds MAX_UPLOAD_BYTES={service.max_upload_bytes}",
                            )
                        handle.write(chunk)
            finally:
                await video.close()

            reference = (title, library_episode.strip(), details, cover_path, library_series_id) if (
                title or library_series_id
            ) else None
            status_path = job_root / "status.json"
            record = {
                "job_id": job_id,
                "status": "queued",
                "filename": filename,
                "size_bytes": size,
                "kind": "reference" if reference else "query",
                "created_at": now_iso(),
                "updated_at": now_iso(),
            }
            atomic_write_json(status_path, record)
            if storage is not None:
                storage.save_job(record)
            background_tasks.add_task(
                _run_job, video_path, output_dir, status_path, job_id, library, reference,
                upload_workspace=upload_workspace,
            )
        except BaseException:
            if upload_workspace is not None:
                upload_workspace.cleanup()
            shutil.rmtree(job_root, ignore_errors=True)
            raise
        return {
            "job_id": job_id,
            "status": "queued",
            "status_url": f"/v1/jobs/{job_id}",
            "manifest_url": f"/v1/jobs/{job_id}/manifest",
        }

    def _job_root(job_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise HTTPException(status_code=404, detail="job not found")
        root = (service.jobs_dir / job_id).resolve()
        if not root.is_dir():
            raise HTTPException(status_code=404, detail="job not found")
        return root

    def _job_status(root: Path):
        if storage is not None:
            record = storage.get_job(root.name)
            if record is not None:
                return record
        status_path = root / "status.json"
        if not status_path.exists():
            raise HTTPException(status_code=404, detail="job status not found")
        return _read_json(status_path)

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str):
        return JSONResponse(content=_job_status(_job_root(job_id)))

    @app.get("/v1/jobs/{job_id}/manifest")
    def get_manifest(job_id: str):
        root = _job_root(job_id)
        path = root / "output" / "manifest.json"
        if not path.exists():
            raise HTTPException(status_code=409, detail="manifest is not ready")
        return JSONResponse(content=_read_json(path))

    def _completed_manifest(root: Path) -> dict:
        path = root / "output" / "manifest.json"
        if not path.is_file() or _job_status(root)["status"] != "completed":
            raise HTTPException(status_code=409, detail="任务尚未完成")
        return _read_json(path)

    def _source_video(root: Path, directory: Path | None = None) -> Path:
        if storage is not None:
            try:
                materialized = storage.materialize_job(root, directory, prefer_hls=True)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail="原视频不可用") from exc
            except OSError as exc:
                raise HTTPException(status_code=502, detail="无法读取参考分集视频") from exc
            if materialized is not None:
                return materialized
        path = root / "input" / _completed_manifest(root)["source"]["filename"]
        if not path.is_file():
            raise HTTPException(status_code=404, detail="原视频不可用")
        return path

    @app.get("/v1/jobs/{job_id}/cover")
    def get_job_cover(job_id: str):
        root = _job_root(job_id)
        cover = root / "previews" / "first-frame.jpg"
        if not cover.is_file():
            source = _source_video(root)
            try:
                FFmpegService(AnalysisConfig.from_env()).extract_first_frame(source, cover)
            except VideoDataError as exc:
                raise HTTPException(status_code=422, detail="无法提取视频首帧") from exc
        if not cover.is_file():
            raise HTTPException(status_code=422, detail="无法提取视频首帧")
        return FileResponse(cover, media_type="image/jpeg")

    @app.api_route("/v1/media/{job_id}", methods=["GET", "HEAD"])
    def play_media(job_id: str, request: Request):
        root = _job_root(job_id)
        manifest = _completed_manifest(root)
        asset = storage.asset(job_id) if storage is not None else None
        if not (asset and asset.get("hls_url")) and manifest["media"].get("audio_timeline_discontinuity"):
            try:
                playback = _playback_source(root, manifest)
            except VideoDataError as exc:
                raise HTTPException(status_code=422, detail="无法生成时间轴校准后的播放视频") from exc
            return FileResponse(playback, media_type="video/mp4")
        return _original_media(root, request, asset=asset)

    def _playback_source(root: Path, manifest: dict) -> Path | str:
        if url := _reference_stream(root):
            return url
        media = manifest["media"]
        if not media.get("audio_timeline_discontinuity"):
            return _source_video(root)
        playback = root / "previews" / "synced-audio.mp4"
        if playback.is_file():
            return playback
        return FFmpegService(AnalysisConfig.from_env()).synchronized_playback(
            _source_video(root), playback, media["video_streams"][0]["codec_name"]
        )

    def _reference_stream(root: Path) -> str | None:
        asset = storage.asset(root.name) if storage is not None else None
        return asset.get("hls_url") if asset else None

    def _original_media(root: Path, request: Request, *, asset):
        if asset is None:
            return FileResponse(_source_video(root))
        if asset.get("hls_url"):
            scratch = tempfile.TemporaryDirectory(prefix="reference-playback-")
            try:
                video = storage.materialize(asset, Path(scratch.name), prefer_hls=True)
                return FileResponse(video, media_type="video/mp4", background=BackgroundTask(scratch.cleanup))
            except OSError as exc:
                scratch.cleanup()
                raise HTTPException(status_code=502, detail="无法读取参考分集的 M3U8") from exc
        try:
            local = storage.local_asset_path(asset)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="原视频不可用") from exc
        if local is not None:
            return FileResponse(local, media_type=mimetypes.guess_type(asset["filename"])[0])
        params = storage.object_parameters(asset)
        if request.method == "HEAD":
            media = storage.s3.head_object(**params)
            return Response(headers={"Accept-Ranges": "bytes", "Content-Length": str(media["ContentLength"])},
                            media_type=media.get("ContentType"))
        byte_range = request.headers.get("range")
        if byte_range:
            if not re.fullmatch(r"bytes=(?:[0-9]+-[0-9]*|-[0-9]+)", byte_range):
                raise HTTPException(status_code=416, detail="不支持的字节范围",
                                    headers={"Content-Range": f"bytes */{asset['size_bytes']}"})
            params["Range"] = byte_range
        try:
            media = storage.s3.get_object(**params)
        except storage.s3.exceptions.ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 416:
                raise HTTPException(status_code=416, detail="字节范围超出文件大小",
                                    headers={"Content-Range": f"bytes */{asset['size_bytes']}"}) from exc
            raise

        def stream():
            with closing(media["Body"]) as body:
                yield from body.iter_chunks(1024 * 1024)

        headers = {"Accept-Ranges": "bytes", "Content-Length": str(media["ContentLength"])}
        if media.get("ContentRange"):
            headers["Content-Range"] = media["ContentRange"]
        media_type = media.get("ContentType") or mimetypes.guess_type(asset["filename"])[0]
        return StreamingResponse(stream(), headers=headers, media_type=media_type,
                                 status_code=206 if media.get("ContentRange") else 200)

    @app.get("/v1/library")
    def get_library():
        items = library.list()
        return {"items": items, "scope": {
            "episodes": len(items),
            "visual": sum(item["frame_count"] > 0 for item in items),
            "text": sum(item["text_count"] > 0 for item in items),
        }}

    def _catalog_series(series_id: str) -> dict:
        with closing(library.connect()) as db:
            item = get_series(db, series_id)
        if item is None:
            raise HTTPException(status_code=404, detail="未找到该短剧")
        return item

    @app.get("/v1/series")
    def get_catalog(q: str = Query("", max_length=200), page: int = Query(1, ge=1)):
        with closing(library.connect()) as db:
            return search_catalog(db, q, page)

    @app.get("/v1/series/{series_id}")
    def get_catalog_item(series_id: str):
        return _catalog_series(series_id) | {"parameter_labels": dict(PARAMETERS)}

    def _save_series(series_id: str, details: dict, title: str | None, cover_path: str | None = None):
        if title is not None and not isinstance(title, str):
            raise HTTPException(status_code=422, detail="剧名必须是文字")
        try:
            with closing(library.connect()) as db, db:
                if not update_series(db, series_id, details, title=title, cover_path=cover_path):
                    raise HTTPException(status_code=404, detail="未找到该短剧")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (sqlite3.IntegrityError, StorageConflict) as exc:
            raise HTTPException(status_code=409, detail="该剧名已存在，请使用其他剧名") from exc

    @app.patch("/v1/series/{series_id}")
    def edit_catalog_item(series_id: str, metadata: dict = Body(...)):
        try:
            details = clean_metadata(metadata)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        _save_series(series_id, details, metadata.get("title"))
        return _catalog_series(series_id)

    @app.put("/v1/series/{series_id}")
    async def save_catalog_item(
        series_id: str, title: str = Form(..., max_length=150),
        library_metadata: str = Form("{}", max_length=18000),
        library_cover: UploadFile | None = File(None),
    ):
        _catalog_series(series_id)
        try:
            details = clean_metadata(json.loads(library_metadata))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if not library_cover:
            _save_series(series_id, details, title)
            return _catalog_series(series_id)
        data, suffix = await _read_cover(library_cover)
        name = f"{series_id}-{uuid.uuid4().hex}.{suffix}"
        series_covers.mkdir(parents=True, exist_ok=True)
        path = series_covers / name
        try:
            path.write_bytes(data)
            _save_series(series_id, details, title, name)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return _catalog_series(series_id)

    @app.get("/v1/series/{series_id}/cover")
    def get_series_cover(series_id: str):
        cover = _catalog_series(series_id)["cover"]
        if not cover or cover["job_id"]:
            raise HTTPException(status_code=404, detail="封面不存在")
        path = series_covers / Path(cover["path"]).name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="封面文件不存在")
        return FileResponse(path)

    def _reference_root(video_id: str) -> Path:
        with closing(library.connect()) as db:
            exists = db.execute("SELECT 1 FROM reference_video WHERE id = ?", (video_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="参考视频不存在")
        return _job_root(video_id)

    @app.get("/v1/library/{video_id}/stream")
    def get_reference_stream(video_id: str):
        root = _reference_root(video_id)
        _completed_manifest(root)
        return {"hls_url": _reference_stream(root)}

    @app.get("/v1/library/{video_id}/media")
    def get_reference_media(video_id: str, request: Request, download: bool = False):
        root = _reference_root(video_id)
        manifest = _completed_manifest(root)
        filename = manifest["source"]["filename"]
        asset = storage.asset(video_id) if storage is not None else None
        if download or (asset and asset.get("hls_url")):
            response = _original_media(root, request, asset=asset)
            if download:
                response.headers["Content-Disposition"] = "attachment; filename*=UTF-8''" + quote(filename)
            return response
        media = manifest["media"]
        if media.get("audio_timeline_discontinuity") or (
            Path(filename).suffix.lower() in {".mp4", ".m4v"}
            and media["video_streams"][0]["codec_name"] == "h264"
        ):
            return play_media(video_id, request)
        source = _source_video(root)
        frames = max(1, round(media["duration_s"] * 25))
        try:
            return FileResponse(_preview_clip(source, root / "previews", 0, frames, full_video=True), media_type="video/mp4")
        except VideoDataError as exc:
            raise HTTPException(status_code=422, detail="无法生成可播放的分集") from exc

    @app.get("/v1/series/{series_id}/download")
    def download_episodes(series_id: str, episodes: str = Query(..., max_length=32000)):
        series = _catalog_series(series_id)
        ids = set(episodes.split(","))
        chosen = [episode for episode in series["episodes"] if episode["id"] in ids]
        if len(chosen) != len(ids):
            raise HTTPException(status_code=422, detail="所选分集不属于此短剧")
        if not chosen:
            raise HTTPException(status_code=422, detail="请选择要下载的分集")
        scratch = tempfile.TemporaryDirectory(prefix="reference-download-")
        directory = Path(scratch.name)
        try:
            sources = [_source_video(_job_root(episode["id"]), directory / episode["id"]) for episode in chosen]
            if len(sources) == 1:
                return FileResponse(sources[0], filename=sources[0].name, background=BackgroundTask(scratch.cleanup))
            archive = directory / "episodes.zip"
            with ZipFile(archive, "w", compression=ZIP_STORED) as bundle:
                for number, source in enumerate(sources, 1):
                    bundle.write(source, arcname=f"{number:03d}_{source.name}")
        except Exception:
            scratch.cleanup()
            raise
        return FileResponse(archive, filename=f"{_safe_filename(series['title'])}.zip",
                            background=BackgroundTask(scratch.cleanup))

    @app.get("/v1/library/{video_id}/preview")
    def get_reference_preview(video_id: str):
        root = _reference_root(video_id)
        media = _completed_manifest(root)["media"]
        frames = int(min(60, media["duration_s"]) * 25)
        try:
            source = _reference_stream(root) or _source_video(root)
            return FileResponse(_preview_clip(source, root / "previews", 0, max(1, frames)), media_type="video/mp4")
        except VideoDataError as exc:
            raise HTTPException(status_code=422, detail="视频预览生成失败") from exc

    def _comparison_report(root: Path):
        if storage is not None:
            report = storage.get_comparison(root.name)
            if report is not None:
                return report
        path = root / "output" / "comparison.json"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="暂无查重结果")
        return _read_json(path)

    @app.get("/v1/jobs/{job_id}/comparison")
    def get_comparison(job_id: str):
        root = _job_root(job_id)
        report = _comparison_report(root)
        manifest_path = root / "output" / "manifest.json"
        if "timing" not in report and manifest_path.is_file():
            report["timing"] = _extraction_timing(_read_json(manifest_path))
        return report

    @app.post("/v1/jobs/{job_id}/comparison")
    def refresh_comparison(job_id: str):
        root = _job_root(job_id)
        if _job_status(root).get("kind") == "reference":
            raise HTTPException(status_code=409, detail="请上传待检视频发起查重")
        manifest = _completed_manifest(root)
        with tempfile.TemporaryDirectory(prefix="video-compare-source-") as scratch:
            try:
                video_path = _source_video(root, Path(scratch))
            except HTTPException:
                video_path = None
            report = _compare_with_timing(library, manifest, job_id, video_path=video_path, recheck=True)
        _store_comparison(storage, root / "output", job_id, report)
        return report

    @app.get("/v1/jobs/{job_id}/matches/{match_index}/{side}.mp4")
    def get_match_preview(job_id: str, match_index: int, side: str, revision: str | None = None):
        root = _job_root(job_id)
        if side not in {"query", "reference"}:
            raise HTTPException(status_code=404, detail="比对片段不存在")
        report = _comparison_report(root)
        if revision and revision != report.get("revision"):
            raise HTTPException(status_code=409, detail="查重结果已刷新，请重新打开")
        hits = report["hits"]
        if not 0 <= match_index < len(hits):
            raise HTTPException(status_code=404, detail="比对片段不存在")
        hit = hits[match_index]
        media_root = root if side == "query" else _job_root(hit["reference_video"]["id"])
        try:
            preview = _preview_clip(
                _playback_source(media_root, _completed_manifest(media_root)), root / "previews",
                hit[side]["start_s"], hit["preview"]["frame_count"],
                rate=hit.get("reference_rate", 1) if side == "reference" else 1,
            )
        except VideoDataError as exc:
            raise HTTPException(status_code=422, detail="对照片段生成失败") from exc
        return FileResponse(preview, media_type="video/mp4")

    @app.get("/v1/jobs/{job_id}/artifacts/{artifact_path:path}")
    def get_artifact(job_id: str, artifact_path: str):
        root = _job_root(job_id)
        output_root = (root / "output").resolve()
        path = (output_root / artifact_path).resolve()
        if output_root not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="artifact not found")
        return FileResponse(path)

    from .assessment import register_assessment

    def run_assessment_job(source: Path, job_id: str):
        root = service.jobs_dir / job_id
        _run_job(source, root / "output", root / "status.json", job_id, library, None)

    def assessment_reference_id(episode_id: str):
        with closing(library.connect()) as db:
            row = db.execute(
                "SELECT s.metadata, s.title FROM reference_video v "
                "JOIN library_series s ON s.id = v.series_id WHERE v.id = ?", (episode_id,),
            ).fetchone()
        if row is None:
            return None
        title = row["title"]
        return json.loads(row["metadata"]).get("source_id") or (title if title.isascii() and title.isdecimal() else None)

    register_assessment(
        app, web_dir=web_dir, jobs_dir=service.jobs_dir, max_video_bytes=service.max_upload_bytes,
        safe_filename=_safe_filename, run_job=run_assessment_job, read_report=_comparison_report,
        reference_metadata=assessment_reference_id,
    )
    return app


try:  # Keep core CLI imports usable without FastAPI installed.
    app = create_app()
except RuntimeError:
    app = None


def main() -> None:
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("install API dependencies with: pip install -e '.[api]'") from exc
    uvicorn.run(
        "video_compare_data.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    main()

