from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from .config import MAX_VISION_OCR_PROCESSES
from .errors import VideoDataError
from .utils import run_command


_SOURCE = Path(__file__).with_suffix(".swift")
_BUILD_LOCK = Lock()
_POOL = ThreadPoolExecutor(max_workers=MAX_VISION_OCR_PROCESSES, thread_name_prefix="vision-ocr")
_LANGUAGE_ALIASES = {"chi_sim": "zh-Hans", "chi_tra": "zh-Hant", "eng": "en-US"}


def _binary_path() -> Path:
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    return Path.home() / "Library/Caches/video-compare-data" / f"vision-ocr-{platform.machine()}-{digest}"


def vision_ocr_available() -> bool:
    return sys.platform == "darwin" and (
        os.access(_binary_path(), os.X_OK) or shutil.which("swiftc") is not None
    )


def _vision_binary() -> Path:
    destination = _binary_path()
    with _BUILD_LOCK:
        if os.access(destination, os.X_OK):
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="vision-build-", dir=destination.parent) as directory:
            binary = Path(directory) / "vision-ocr"
            run_command(["swiftc", "-O", str(_SOURCE), "-o", str(binary)], timeout_s=120)
            os.replace(binary, destination)
    return destination


def _recognize_batch(binary: Path, request: Path, frame_count: int, timeout_s: int) -> list[dict]:
    try:
        result = run_command([str(binary), str(request)], timeout_s=timeout_s)
        frames = json.loads(result.stdout)
        if not isinstance(frames, list) or len(frames) != frame_count:
            raise ValueError("unexpected number of Vision OCR frames")
        return frames
    except (VideoDataError, OSError, ValueError) as exc:
        return [{"error": str(exc).partition("\n")[0] or type(exc).__name__, "lines": []}] * frame_count


def recognize_with_vision(
    paths: list[Path], languages: str, workers: int, timeout_s: int,
) -> tuple[list[dict | None], dict, list[str]]:
    metadata = {
        "backend": "vision", "status": "completed", "requested_frame_count": len(paths), "batch_count": 0,
    }
    if not paths:
        return [], metadata, []
    if not vision_ocr_available():
        metadata["status"] = "tool_missing"
        return [], metadata, ["Apple Vision OCR requires macOS and the Swift toolchain"]
    try:
        binary = _vision_binary()
    except (VideoDataError, OSError) as exc:
        metadata["status"] = "failed"
        detail = str(exc).partition("\n")[0]
        return [], metadata, [f"Apple Vision OCR could not build its helper: {detail}"]

    requested = [lang.strip() for lang in languages.replace(",", "+").split("+") if lang.strip()]
    language_list = [_LANGUAGE_ALIASES.get(lang, lang) for lang in requested]
    batch_count = min(workers, len(paths))
    metadata.update(languages=language_list, batch_count=batch_count)
    with tempfile.TemporaryDirectory(prefix="vision-ocr-") as directory:
        requests = []
        for index in range(batch_count):
            start = index * len(paths) // batch_count
            end = (index + 1) * len(paths) // batch_count
            request = Path(directory) / f"frames-{index}.json"
            request.write_text(json.dumps({
                "paths": [str(path.resolve()) for path in paths[start:end]], "languages": language_list,
            }), encoding="utf-8")
            requests.append((request, end - start))
        futures = [_POOL.submit(_recognize_batch, binary, request, count, timeout_s) for request, count in requests]
        frames = [frame for future in futures for frame in future.result()]

    errors = [frame["error"] for frame in frames if frame.get("error")]
    if errors:
        metadata.update(status="partial" if len(errors) < len(paths) else "failed", failed_frame_count=len(errors))
        warnings = [f"Apple Vision OCR failed on {len(errors)}/{len(paths)} frames: {errors[0]}"]
    else:
        warnings = []
    return [None if frame.get("error") else frame for frame in frames], metadata, warnings
