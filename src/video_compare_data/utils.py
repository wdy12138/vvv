from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Iterable

from .errors import CommandError, ToolNotFoundError


def ensure_tool(command: str) -> str:
    resolved = shutil.which(command)
    if not resolved:
        raise ToolNotFoundError(f"required command not found: {command}")
    return resolved


def run_command(
    argv: list[str],
    *,
    timeout_s: int,
    text: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess:
    options = {}
    if sys.platform == "darwin" and (executable := shutil.which(argv[0])):
        # Python 3.12 on macOS only takes its posix_spawn path with an explicit executable
        # and close_fds=False. A fork can deadlock before exec when gRPC threads are active.
        options.update(executable=os.path.abspath(executable), close_fds=False)
    try:
        completed = subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=text,
            timeout=timeout_s,
            check=False,
            **options,
        )
    except FileNotFoundError as exc:
        raise ToolNotFoundError(f"required command not found: {argv[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise CommandError(f"command timed out after {timeout_s}s: {argv[0]}") from exc
    if check and completed.returncode != 0:
        stderr = completed.stderr if text else completed.stderr.decode("utf-8", "replace")
        stderr = stderr.strip()[-4000:]
        raise CommandError(f"{argv[0]} exited with {completed.returncode}: {stderr}")
    return completed


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[^0-9a-z\u3400-\u9fff]+", "", text)


def simhash64(text: str, ngram: int = 3) -> str | None:
    normalized = normalize_text(text)
    if not normalized:
        return None
    if len(normalized) <= ngram:
        tokens = [normalized]
    else:
        tokens = [normalized[index : index + ngram] for index in range(len(normalized) - ngram + 1)]
    weights = [0] * 64
    for token in tokens:
        value = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            weights[bit] += 1 if value & (1 << bit) else -1
    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return f"{result:016x}"


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def tool_version(command: str, timeout_s: int = 10) -> str | None:
    try:
        result = run_command([command, "-version"], timeout_s=timeout_s, check=False)
        line = (result.stdout or result.stderr).splitlines()
        return line[0].strip() if line else None
    except Exception:
        return None


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def relative_path(path: Path | None, root: Path) -> str | None:
    if path is None:
        return None
    return path.resolve().relative_to(root.resolve()).as_posix()


def unique_preserving_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
