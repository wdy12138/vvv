from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import BinaryIO
from zipfile import ZipInfo


LEVEL_NAMES = ("一级", "二级", "三级", "四级", "五级")
SAMPLES_PER_LEVEL = 50
MANIFEST_LIMIT = 4 * 1024 * 1024


class AssessmentInputError(ValueError):
    pass


class AssessmentSizeError(AssessmentInputError):
    pass


def parse_level(value: object) -> int | None:
    label = str(value).strip().casefold()
    if label in LEVEL_NAMES:
        return LEVEL_NAMES.index(label) + 1
    match = re.fullmatch(r"(?:t([1-5])|([1-5])级?)", label)
    return int(match[1] or match[2]) if match else None


def relative_name(value: str) -> str:
    path = PurePosixPath(value.replace("\\", "/"))
    if not path.parts or path.is_absolute() or ".." in path.parts or ":" in path.parts[0]:
        raise AssessmentInputError("文件路径格式无效")
    return path.as_posix()


def zip_name(entry: ZipInfo) -> str:
    name = entry.filename
    if not entry.flag_bits & 0x800:
        raw = name.encode("cp437")
        for encoding in ("utf-8", "gb18030"):
            try:
                return raw.decode(encoding)
            except UnicodeDecodeError:
                continue
    return name


def ignored(name: str) -> bool:
    return any(part == "__MACOSX" or part.startswith(".") for part in PurePosixPath(name).parts)


def read_manifest(source: BinaryIO) -> tuple[dict, dict]:
    raw = source.read(MANIFEST_LIMIT + 1)
    if len(raw) > MANIFEST_LIMIT:
        raise AssessmentSizeError("样本清单超过 4 MiB")
    try:
        document = json.loads(raw.decode("utf-8-sig"))
        rows = document["样本"] if isinstance(document, dict) else document
        if not isinstance(rows, list):
            raise ValueError
        by_path = {}
        by_name = {}
        for row in rows:
            path = relative_name(row["文件"])
            level = parse_level(row["级别"])
            if level is None or path in by_path:
                raise ValueError
            number = str(row.get("样片编号") or PurePosixPath(path).stem)
            by_path[path] = level, number
            name = PurePosixPath(path).name
            by_name[name] = None if name in by_name else (level, number)
        return by_path, by_name
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise AssessmentInputError("样本清单需提供无重复的文件路径和 1–5 级的等级") from exc


@dataclass(frozen=True)
class AssessmentSample:
    relative_path: str
    level: int
    sample_number: str

    @property
    def filename(self) -> str:
        return PurePosixPath(self.relative_path).name


def classify_samples(names: list[str], selected: int | None, manifest: tuple[dict, dict]) -> list[AssessmentSample]:
    by_path, by_name = manifest
    counts: Counter[int] = Counter()
    seen = set()
    samples = []
    for name in names:
        path = PurePosixPath(name)
        entry = None
        for index in range(len(path.parts)):
            if entry := by_path.get("/".join(path.parts[index:])):
                break
        entry = entry or by_name.get(path.name)
        directory_level = next((level for part in reversed(path.parts[:-1])
                                if (level := parse_level(part)) is not None), None)
        match = re.match(r"(T[1-5]|[1-5]级|[一二三四五]级)[_ .-]", path.name, re.IGNORECASE)
        filename_level = parse_level(match[1]) if match else None
        levels = {level for level in (selected, directory_level, filename_level, entry[0] if entry else None)
                  if level is not None}
        if len(levels) != 1:
            reason = "等级冲突" if levels else "缺少等级"
            raise AssessmentInputError(f"{path.name} {reason}，请检查分级目录或样本清单")
        level = levels.pop()
        number = entry[1] if entry else path.stem
        key = level, number.casefold()
        if key in seen:
            raise AssessmentInputError(f"{LEVEL_NAMES[level - 1]}有重复的样片编号 {number}")
        seen.add(key)
        counts[level] += 1
        samples.append(AssessmentSample(name, level, number))
    expected = [selected] if selected is not None else range(1, 6)
    mismatches = [f"{LEVEL_NAMES[level - 1]} {counts[level]}/{SAMPLES_PER_LEVEL}" for level in expected
                  if counts[level] != SAMPLES_PER_LEVEL]
    if mismatches:
        raise AssessmentInputError("视频数量不符合要求（" + "、".join(mismatches) + "）")

    def sample_order(sample: AssessmentSample):
        parts = re.split(r"([0-9]+)", sample.sample_number.casefold())
        number = tuple(int(part) if index % 2 else part for index, part in enumerate(parts))
        return sample.level, number, sample.relative_path

    return sorted(samples, key=sample_order)
