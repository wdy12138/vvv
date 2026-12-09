from __future__ import annotations

import csv
import io
import json
import os
import re
import shutil
import tempfile
from collections import defaultdict
from base64 import b64encode
from difflib import SequenceMatcher
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

from .config import AnalysisConfig
from .utils import normalize_text, run_command


_BAILIAN_OCR_PROMPT = (
    "请按原文逐行输出图片中清晰可见的文字，保留原有语言、标点和换行。"
    "不要翻译、补全或添加说明。如果没有可读文字，只返回 <NO_TEXT>。"
)


class _BailianResponseError(ValueError):
    """A provider error safe to include in a job manifest."""


class OCRService:
    def __init__(self, config: AnalysisConfig):
        self.config = config

    def _available_languages(self, command: str) -> set[str]:
        completed = run_command(
            [command, "--list-langs"],
            timeout_s=30,
            check=False,
        )
        return {
            line.strip()
            for line in completed.stdout.splitlines()
            if line.strip() and not line.lower().startswith("list of available")
        }

    def _resolve_languages(self, command: str, warnings: list[str]) -> str | None:
        available = self._available_languages(command)
        requested = [item for item in self.config.ocr_languages.split("+") if item]
        usable = [item for item in requested if item in available]
        missing = [item for item in requested if item not in available]
        if missing:
            warnings.append(
                "Tesseract language packs unavailable: " + ", ".join(missing)
            )
        if usable:
            return "+".join(usable)
        if "eng" in available:
            warnings.append("OCR fell back to the installed English language pack")
            return "eng"
        return next(iter(sorted(available)), None)

    def _recognize_frame(self, command: str, image_path: Path, languages: str) -> dict:
        completed = run_command(
            [
                command,
                str(image_path),
                "stdout",
                "-l",
                languages,
                "--psm",
                "6",
                "-c",
                "tessedit_create_tsv=1",
            ],
            timeout_s=self.config.command_timeout_s,
            check=False,
        )
        if completed.returncode != 0:
            return {"text": "", "confidence": None, "lines": [], "error": completed.stderr.strip()[-500:]}

        reader = csv.DictReader(io.StringIO(completed.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
        if not reader.fieldnames or not {"page_num", "text", "conf"}.issubset(reader.fieldnames):
            return {"text": "", "confidence": None, "lines": [], "error": "Tesseract 未返回 TSV"}
        return self._parse_tesseract_rows(reader)

    def _parse_tesseract_rows(self, reader) -> dict:
        groups: dict[tuple[str, str, str], list[dict]] = {}
        for row in reader:
            text = (row.get("text") or "").strip()
            try:
                confidence = float(row.get("conf") or -1)
            except ValueError:
                confidence = -1
            if not text or confidence < self.config.ocr_min_confidence:
                continue
            key = (row.get("block_num", "0"), row.get("par_num", "0"), row.get("line_num", "0"))
            try:
                token = {
                    "text": text,
                    "confidence": confidence,
                    "left": int(row.get("left") or 0),
                    "top": int(row.get("top") or 0),
                    "width": int(row.get("width") or 0),
                    "height": int(row.get("height") or 0),
                }
            except ValueError:
                continue
            groups.setdefault(key, []).append(token)

        lines: list[dict] = []
        for tokens in groups.values():
            left = min(token["left"] for token in tokens)
            top = min(token["top"] for token in tokens)
            right = max(token["left"] + token["width"] for token in tokens)
            bottom = max(token["top"] + token["height"] for token in tokens)
            text = " ".join(token["text"] for token in tokens)
            lines.append(
                {
                    "text": text,
                    "confidence": round(sum(token["confidence"] for token in tokens) / len(tokens), 2),
                    "bbox": [left, top, right, bottom],
                }
            )
        lines.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        full_text = "\n".join(item["text"] for item in lines)
        confidence = (
            round(sum(item["confidence"] for item in lines) / len(lines), 2) if lines else None
        )
        return {"text": full_text, "confidence": confidence, "lines": lines}

    def _recognize_tesseract_batch(self, command: str, paths: list[Path], languages: str) -> list[dict]:
        if not paths:
            return []
        with tempfile.TemporaryDirectory(prefix="video-ocr-") as directory:
            manifest = Path(directory) / "frames.txt"
            manifest.write_text("".join(f"{path.resolve()}\n" for path in paths), encoding="utf-8")
            completed = run_command(
                [command, str(manifest), "stdout", "-l", languages, "--psm", "6", "-c", "tessedit_create_tsv=1"],
                timeout_s=self.config.command_timeout_s, check=False,
            )
        if completed.returncode:
            return [self._recognize_frame(command, path, languages) for path in paths]
        reader = csv.DictReader(io.StringIO(completed.stdout), delimiter="\t", quoting=csv.QUOTE_NONE)
        if not reader.fieldnames or not {"page_num", "text", "conf"}.issubset(reader.fieldnames):
            return [self._recognize_frame(command, path, languages) for path in paths]
        pages = defaultdict(list)
        for row in reader:
            pages[row["page_num"]].append(row)
        if len(pages) != len(paths) or any(str(i) not in pages for i in range(1, len(paths) + 1)):
            return [self._recognize_frame(command, path, languages) for path in paths]
        return [self._parse_tesseract_rows(pages[str(i)]) for i in range(1, len(paths) + 1)]

    def _subtitle_frames(self, frame_paths: list[Path], interval_s: float) -> tuple[list[int], list[str]]:
        try:
            import cv2
        except ImportError:
            return list(range(len(frame_paths))), ["OpenCV unavailable, OCR will process each subtitle frame"]

        representatives: list[int] = []
        previous = None
        latest = 0
        for index, path in enumerate(frame_paths):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            edges = None
            if image is not None:
                width = min(image.shape[1], 480)
                height = max(1, round(image.shape[0] * width / image.shape[1]))
                gray = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
                edges = cv2.Canny(gray, 70, 150)
            same_region = (edges is not None and previous is not None and edges.shape == previous.shape
                           and cv2.countNonZero(cv2.bitwise_xor(edges, previous)) <= max(
                               4, 0.12 * cv2.countNonZero(cv2.bitwise_or(edges, previous))
                           ))
            if not same_region or (index - latest) * interval_s >= self.config.ocr_interval_s:
                latest = index
                previous = edges
            representatives.append(latest)
        return representatives, []

    def _recognize_bailian(self, frame_paths: list[Path]) -> tuple[list[dict], dict, list[str]]:
        model = self.config.bailian_ocr_model
        metadata = {"backend": "bailian", "model": model, "status": "completed",
                    "requested_frame_count": len(frame_paths)}
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        base_url = self.config.bailian_ocr_base_url
        if not api_key or not base_url or not model.strip():
            metadata["status"] = "configuration_missing"
            return [], metadata, ["Bailian OCR requires ocr.base_url, ocr.model and ocr.api_key"]
        try:
            url = urlsplit(base_url.strip())
            host, port = url.hostname, url.port
            if url.scheme != "https" or not host or url.username is not None or url.query or url.fragment:
                raise ValueError
        except ValueError:
            metadata["status"] = "configuration_invalid"
            return [], metadata, ["Bailian OCR requires an HTTPS base URL without credentials, query or fragment"]

        endpoint = url.path.rstrip("/")
        if not endpoint.endswith("/chat/completions"):
            endpoint += "/chat/completions"
        connection = HTTPSConnection(host, port=port, timeout=25)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        frames: list[dict] = []
        warnings: list[str] = []

        try:
            for index, frame in enumerate(frame_paths, 1):
                try:
                    result = self._recognize_bailian_frame(connection, endpoint, headers, model, frame)
                except _BailianResponseError as exc:
                    warnings.append(f"Bailian OCR stopped at frame {index}: {exc}")
                    break
                except (OSError, HTTPException, ValueError):
                    warnings.append(f"Bailian OCR stopped at frame {index}: request or response failed")
                    break
                frames.append(result)
        finally:
            connection.close()

        if warnings:
            metadata["status"] = "partial" if frames else "failed"
        return frames, metadata, warnings

    @staticmethod
    def _recognize_bailian_frame(
        connection: HTTPSConnection, endpoint: str, headers: dict, model: str, frame: Path
    ) -> dict:
        encoded = b64encode(frame.read_bytes()).decode("ascii")
        image_type = "png" if frame.suffix == ".png" else "jpeg"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/{image_type};base64,{encoded}"}},
                {"type": "text", "text": _BAILIAN_OCR_PROMPT},
            ]}],
        }
        connection.request("POST", endpoint, body=json.dumps(payload).encode("utf-8"), headers=headers)
        response = connection.getresponse()
        with response:
            if response.status != 200:
                raise _BailianResponseError(f"HTTP {response.status}")
            reply = json.loads(response.read())
        try:
            choice = reply["choices"][0]
            text = choice["message"]["content"]
            if not isinstance(text, str) or choice.get("finish_reason") not in (None, "stop"):
                raise ValueError
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise _BailianResponseError("incomplete or invalid text response") from exc
        text = text.strip()
        if text == "<NO_TEXT>":
            text = ""
        lines = [{"text": line, "confidence": None, "bbox": None} for line in text.splitlines() if line.strip()]
        return {"text": text, "confidence": None, "lines": lines}

    @staticmethod
    def _similar(left: str, right: str) -> bool:
        left_normalized = normalize_text(left)
        right_normalized = normalize_text(right)
        if not left_normalized or not right_normalized:
            return False
        return SequenceMatcher(None, left_normalized, right_normalized).ratio() >= 0.92

    def recognize(
        self, frame_paths: list[Path], interval_s: float
    ) -> tuple[list[dict], list[dict], dict, list[str]]:
        if self.config.ocr_backend == "none" or not self.config.ocr_region or not self.config.ocr_light_text:
            return self._recognize_frames(frame_paths, frame_paths, interval_s)
        try:
            import cv2
        except ImportError:
            frames, segments, metadata, warnings = self._recognize_frames(frame_paths, frame_paths, interval_s)
            return frames, segments, metadata, warnings + ["OpenCV unavailable, used the original subtitle colors"]

        with tempfile.TemporaryDirectory(prefix="video-subtitle-mask-") as directory:
            inputs: list[Path] = []
            for path in frame_paths:
                image = cv2.imread(str(path))
                if image is None:
                    inputs.append(path)
                    continue
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, (0, 0, 198), (180, 105, 255))
                masked = Path(directory) / path.with_suffix(".png").name
                inputs.append(masked if cv2.imwrite(str(masked), cv2.bitwise_not(mask)) else path)
            return self._recognize_frames(frame_paths, inputs, interval_s)

    def _recognize_frames(
        self, frame_paths: list[Path], inputs: list[Path], interval_s: float
    ) -> tuple[list[dict], list[dict], dict, list[str]]:
        warnings: list[str] = []
        if self.config.ocr_backend == "none":
            return [], [], {"backend": "none", "status": "disabled"}, warnings
        representatives = list(range(len(frame_paths)))
        if self.config.ocr_region:
            representatives, warnings = self._subtitle_frames(inputs, interval_s)
        selected = list(dict.fromkeys(representatives))
        paths = [inputs[index] for index in selected]
        if self.config.ocr_backend == "bailian":
            recognized, metadata, provider_warnings = self._recognize_bailian(paths)
            warnings.extend(provider_warnings)
        else:
            command = shutil.which(self.config.tesseract_command)
            if not command:
                warnings.append(
                    f"OCR skipped because command '{self.config.tesseract_command}' is not installed"
                )
                return [], [], {"backend": "tesseract", "status": "tool_missing"}, warnings
            languages = self._resolve_languages(command, warnings)
            if not languages:
                warnings.append("OCR skipped because Tesseract has no installed language data")
                return [], [], {"backend": "tesseract", "status": "language_data_missing"}, warnings
            recognized = self._recognize_tesseract_batch(command, paths, languages)
            metadata = {"backend": "tesseract", "status": "completed", "languages": languages, "output_format": "tsv"}

        by_frame = dict(zip(selected, recognized))
        frame_results = [
            by_frame[representative] | {"frame_index": index, "timestamp_s": round(index * interval_s, 3),
                                       "path": frame_paths[index]}
            for index, representative in enumerate(representatives) if representative in by_frame
        ]
        if self.config.ocr_region:
            metadata.update(region=self.config.ocr_region, sampled_frame_count=len(frame_paths),
                            recognition_frame_count=len(recognized))

        segments: list[dict] = []
        for frame in frame_results:
            if not frame.get("text"):
                continue
            timestamp = frame["timestamp_s"]
            candidate = {
                "start_s": timestamp,
                "end_s": round(timestamp + interval_s, 3),
                "text": frame["text"],
                "source": "ocr",
                "confidence": frame.get("confidence"),
                "frame_indices": [frame["frame_index"]],
                "lines": frame.get("lines", []),
            }
            adjacent = not self.config.ocr_region or (segments and
                frame["frame_index"] == segments[-1]["frame_indices"][-1] + 1)
            if segments and adjacent and self._similar(segments[-1]["text"], candidate["text"]):
                previous = segments[-1]
                previous["end_s"] = candidate["end_s"]
                previous["frame_indices"].append(frame["frame_index"])
                if candidate["confidence"] is not None and (
                    previous["confidence"] is None or candidate["confidence"] > previous["confidence"]
                ):
                    previous["text"] = candidate["text"]
                    previous["confidence"] = candidate["confidence"]
                    previous["lines"] = candidate["lines"]
            else:
                segments.append(candidate)

        metadata.update(frame_count=len(frame_results), segment_count=len(segments))
        return frame_results, segments, metadata, warnings
