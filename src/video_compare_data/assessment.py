from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

from .assessment_excel import build_answer_card
from .assessment_input import (
    LEVEL_NAMES, AssessmentInputError, AssessmentSizeError, classify_samples, ignored, parse_level,
    read_manifest, relative_name, zip_name,
)
from .utils import atomic_write_json, now_iso


logger = logging.getLogger(__name__)
ANSWER_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
MANIFEST_NAMES = {"样本清单.json", "manifest.json"}
MAX_BATCH_BYTES = 50 * 1024**3
CHUNK_BYTES = 1024**2
IMPORT_LEDGER = Path("library-import/original-video-1-5.jsonl")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_video(source: BinaryIO, target: Path, limit: int) -> int:
    total = 0
    with target.open("wb") as output:
        while chunk := source.read(CHUNK_BYTES):
            total += len(chunk)
            if total > limit:
                raise AssessmentSizeError("待检视频超过单条或批次上传大小限制")
            output.write(chunk)
    if total == 0:
        raise AssessmentInputError("待检视频为空")
    return total


def _input_files(files: list[UploadFile], paths: list[str], selected: int | None, stack: ExitStack):
    if paths and len(paths) != len(files):
        raise AssessmentInputError("文件与相对路径数量不一致")
    entries = [(relative_name(name), upload) for name, upload in zip(
        paths or [file.filename or "" for file in files], files,
    )]
    if len(entries) == 1 and PurePosixPath(entries[0][0]).suffix.lower() == ".zip":
        archive = stack.enter_context(ZipFile(entries[0][1].file))
        members = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = relative_name(zip_name(info))
            if ignored(name):
                continue
            if name in members:
                raise AssessmentInputError(f"ZIP 中存在重复文件路径 {name}")
            members[name] = info
        if sum(info.file_size for name, info in members.items() if name.lower().endswith(".mp4")) > MAX_BATCH_BYTES:
            raise AssessmentSizeError("ZIP 内待检视频总量超过 50 GiB")
        entries = list(members.items())
        open_file = lambda info: archive.open(info)
    else:
        if any(name.lower().endswith(".zip") for name, _ in entries):
            raise AssessmentInputError("请单独提交一个 ZIP，或一次选择一组 MP4")
        open_file = lambda upload: upload.file

    videos = {}
    manifest = None
    for name, source in entries:
        if ignored(name):
            continue
        path = PurePosixPath(name)
        if path.suffix.lower() == ".mp4":
            if name in videos:
                raise AssessmentInputError(f"存在重复文件路径 {name}")
            videos[name] = source
        elif path.name.lower() in MANIFEST_NAMES:
            if manifest is not None:
                raise AssessmentInputError("只支持一份样本清单")
            with open_file(source) as stream:
                manifest = read_manifest(stream)
    samples = classify_samples(list(videos), selected, manifest or ({}, {}))
    return samples, videos, open_file


def _imported_references(path: Path) -> dict:
    if not path.is_file():
        return {}
    references = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            try:
                row = json.loads(line)
                if row.get("state", "completed") != "completed":
                    continue
                member = relative_name(row.get("relative_path") or row["member"])
                title = str(row.get("title", ""))
                folder = PurePosixPath(member).parent.name
                show_id = row.get("source_id") or row.get("show_id") or next(
                    (value for value in (folder, title) if value.isascii() and value.isdecimal()), None,
                )
                references[row["job_id"]] = (show_id, member)
            except (ValueError, KeyError, TypeError, AttributeError):
                logger.warning("跳过考核原片导入记录中的无效条目")
    return references


def register_assessment(
    app: FastAPI, *, web_dir: Path, jobs_dir: Path, max_video_bytes: int, safe_filename,
    run_job, read_report, reference_metadata,
):
    batches = jobs_dir / "_assessments"
    default_ledger = jobs_dir.parent / IMPORT_LEDGER
    if not default_ledger.is_file():
        default_ledger = Path("data") / IMPORT_LEDGER
    ledger = Path(os.getenv("ASSESSMENT_REFERENCE_MAP", str(default_ledger)))
    grade_four_workers = int(os.getenv("ASSESSMENT_LEVEL4_WORKERS", "4"))
    if not 1 <= grade_four_workers < 8:
        raise ValueError("ASSESSMENT_LEVEL4_WORKERS 应为 1–7")
    workers = {1: 8, 2: 8, 3: 8, 4: grade_four_workers, 5: 1}
    queue_lock = Lock()

    def read_batch(batch_id: str) -> tuple[Path, dict]:
        if not re.fullmatch(r"[0-9a-f]{32}", batch_id):
            raise HTTPException(404, "未找到考核批次")
        path = batches / (batch_id + ".json")
        if not path.is_file():
            raise HTTPException(404, "未找到考核批次")
        return path, _read_json(path)

    def update_batch(path: Path, batch: dict, **values):
        batch.update(values, updated_at=now_iso())
        atomic_write_json(path, batch)

    def sample_result(sample: dict) -> dict:
        root = jobs_dir / sample["job_id"]
        state = _read_json(root / "status.json")
        result = {**sample, "status": state["status"], "stage": state.get("stage"), "error": state.get("error"),
                  "processing_s": state.get("processing_s"), "warnings": state.get("warnings", [])}
        snapshot = root / "assessment-result.json"
        if snapshot.is_file():
            return result | _read_json(snapshot)
        if state["status"] != "completed":
            return result
        return result | {"status": "running", "stage": "summarizing"}

    def summarize(root: Path, state: dict, sources: dict) -> dict:
        report = read_report(root)
        first = next(iter(report["hits"]), None)
        result = {"duration_s": _read_json(root / "output" / "manifest.json")["media"]["duration_s"],
                  "hit": None, "warnings": state.get("warnings", [])}
        if first:
            reference = first["reference_video"]
            show_id, relative_path = sources.get(reference["id"], (None, None))
            show_id = show_id or reference_metadata(reference["id"])
            result["hit"] = {**reference, "show_id": str(show_id) if show_id else None,
                             "relative_path": relative_path, "score": first["score"],
                             "query": first["query"], "reference": first["reference"]}
            if not (show_id and relative_path):
                result["warnings"] = [*result["warnings"], "缺少考核原剧 ID 或原片相对路径"]
        return result

    def run_batch(path: Path):
        with queue_lock:
            batch = _read_json(path)
            if batch["status"] not in {"queued", "running"}:
                return
            try:
                sources = _imported_references(ledger)

                def run_sample(sample: dict):
                    root = jobs_dir / sample["job_id"]
                    snapshot = root / "assessment-result.json"
                    if snapshot.is_file():
                        return
                    try:
                        state = _read_json(root / "status.json")
                        if state["status"] not in {"completed", "failed"}:
                            run_job(root / "input" / sample["stored_filename"], sample["job_id"])
                            state = _read_json(root / "status.json")
                        if state["status"] == "completed":
                            atomic_write_json(snapshot, summarize(root, state, sources))
                    except Exception:
                        logger.exception("无法汇总考核任务 %s", sample["job_id"])
                        atomic_write_json(snapshot, {"status": "failed", "error": "无法汇总查重结果"})

                for level, group in groupby(batch["samples"], key=lambda sample: sample["level"]):
                    update_batch(path, batch, status="running", active_level=level)
                    with ThreadPoolExecutor(max_workers=workers[level]) as pool:
                        for _ in pool.map(run_sample, group):
                            pass
                update_batch(path, batch, status="completed", active_level=None)
            except Exception:
                logger.exception("考核批次 %s 处理异常", batch["id"])
                update_batch(path, batch, status="failed", active_level=None, error="批次处理异常，请查看服务日志")

    @app.get("/assessment/full", include_in_schema=False)
    @app.get("/assessment/single", include_in_schema=False)
    def assessment_page():
        return FileResponse(web_dir / "assessment.html", headers={"Cache-Control": "no-cache"})

    @app.get("/v1/assessments/config")
    def assessment_config():
        return {"workers": workers, "levels": LEVEL_NAMES}

    @app.post("/v1/assessments", status_code=202)
    def submit_assessment(
        background: BackgroundTasks, mode: str = Form(...), level: str | None = Form(None),
        files: list[UploadFile] = File(...), paths: list[str] = Form(default=[]),
    ):
        selected = parse_level(level) if level else None
        if mode not in {"full", "single"} or (mode == "single") != (selected is not None) or (level and selected is None):
            raise HTTPException(422, "请选择全量考核，或选择单级考核及其等级")
        if len(files) > 251:
            raise HTTPException(422, "每批最多提交 250 个 MP4 和一份样本清单")
        if sum(file.size or 0 for file in files) > MAX_BATCH_BYTES:
            raise HTTPException(413, "批次上传大小超过 50 GiB")
        batches.mkdir(exist_ok=True)
        batch_id = uuid.uuid4().hex
        path = batches / (batch_id + ".json")
        records = []
        created = []
        saved = False
        try:
            with ExitStack() as stack:
                samples, videos, open_file = _input_files(files, paths, selected, stack)
                available = MAX_BATCH_BYTES
                for sample in samples:
                    job_id = uuid.uuid4().hex
                    root = jobs_dir / job_id
                    (root / "input").mkdir(parents=True)
                    created.append(root)
                    stem = safe_filename(PurePosixPath(sample.filename).stem)
                    filename = stem.encode("utf-8")[:251].decode("utf-8", errors="ignore") + ".mp4"
                    with open_file(videos[sample.relative_path]) as source:
                        size = _save_video(source, root / "input" / filename, min(available, max_video_bytes))
                    available -= size
                    atomic_write_json(root / "status.json", {
                        "status": "queued", "job_id": job_id, "kind": "query", "filename": filename,
                        "size_bytes": size, "created_at": now_iso(), "updated_at": now_iso(),
                    })
                    records.append({"job_id": job_id, "level": sample.level, "sample_number": sample.sample_number,
                                    "filename": sample.filename, "stored_filename": filename})
            atomic_write_json(path, {"id": batch_id, "mode": mode, "level": selected, "samples": records,
                                     "status": "queued", "active_level": None, "updated_at": now_iso()})
            saved = True
        except AssessmentSizeError as exc:
            raise HTTPException(413, str(exc)) from exc
        except (AssessmentInputError, BadZipFile, NotImplementedError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(422, "无法读取 ZIP，请检查是否加密或损坏") from exc
        finally:
            if not saved:
                for root in created:
                    shutil.rmtree(root, ignore_errors=True)
        background.add_task(run_batch, path)
        return {"id": batch_id, "status": "queued"}

    @app.get("/v1/assessments/{batch_id}")
    def assessment_status(batch_id: str):
        _, batch = read_batch(batch_id)
        results = [sample_result(sample) for sample in batch["samples"]]
        return {**batch, "samples": results}

    @app.get("/v1/assessments/{batch_id}/answer-card")
    def assessment_answer(batch_id: str):
        _, batch = read_batch(batch_id)
        if batch["status"] != "completed":
            raise HTTPException(409, "考核批次尚未完成")
        results = [sample_result(sample) for sample in batch["samples"]]
        return Response(build_answer_card(results, batch["level"]), media_type=ANSWER_TYPE,
                        headers={"Content-Disposition": f'attachment; filename="assessment-{batch_id}.xlsx"'})
