from __future__ import annotations

import json
import os
import re
import tempfile
from base64 import b64encode
from difflib import SequenceMatcher
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from urllib.parse import urlsplit

from .config import AnalysisConfig
from .errors import VideoDataError
from .utils import normalize_text
from .vision_ocr import recognize_with_vision


_BAILIAN_OCR_PROMPT = (
    "请按原文逐行输出图片中清晰可见的文字，保留原有语言、标点和换行。"
    "不要翻译、补全或添加说明。如果没有可读文字，只返回 <NO_TEXT>。"
)


class _BailianResponseError(ValueError):
    """A provider error safe to include in a job manifest."""


class OCRService:
    def __init__(self, config: AnalysisConfig):
        self.config = config

    def _recognize_vision(
        self, paths: list[Path], *, cropped: bool = False, timeout_s: int | None = None,
    ) -> tuple[list[dict | None], dict, list[str]]:
        frames, metadata, warnings = recognize_with_vision(
            paths, self.config.ocr_languages, self.config.ocr_vision_workers,
            self.config.command_timeout_s if timeout_s is None else timeout_s,
        )
        threshold = self.config.ocr_crop_min_confidence if cropped else self.config.ocr_min_confidence
        metadata["min_confidence"] = threshold
        for frame in frames:
            if frame is None:
                continue
            lines = [
                line | {"text": line["text"].strip(), "confidence": round(line["confidence"], 2)}
                for line in frame["lines"] if line["text"].strip() and line["confidence"] >= threshold
            ]
            lines.sort(key=lambda line: (line["bbox"][1], line["bbox"][0]))
            frame.update(
                lines=lines,
                text="\n".join(line["text"] for line in lines),
                confidence=round(sum(line["confidence"] for line in lines) / len(lines), 2) if lines else None,
            )
        return frames, metadata, warnings

    def locate_subtitles(
        self, paths: list[Path], width: int, height: int,
    ) -> tuple[tuple[float, float, float, float] | None, str | None]:
        try:
            results, _, warnings = self._recognize_vision(paths, timeout_s=30)
        except (OSError, VideoDataError):
            results, warnings = [], []
        if not any(result is not None for result in results):
            return None, warnings[0] if warnings else "automatic subtitle detection could not read sample frames"

        rows = []
        for index, result in enumerate(results):
            if result is None:
                continue
            for line in result["lines"]:
                left, top, right, bottom = line["bbox"]
                normalized = normalize_text(line["text"])
                if (len(normalized) >= 3 and right - left >= 0.09 * width
                        and 0 <= top < bottom <= height and bottom - top <= 0.12 * height):
                    rows.append((index, normalized, top / height, bottom / height))
        if not rows:
            return None, "no stable subtitle position found"

        # Count frames rather than lines so one multi-line overlay cannot dominate the vote.
        bands = [
            [row for row in rows if abs((row[2] + row[3]) / 2 - (top + bottom) / 2) <= 0.045]
            for _, _, top, bottom in rows
        ]
        bands = [band for band in bands if len({text for _, text, _, _ in band}) >= 2]
        if not bands:
            return None, "no stable subtitle position found"
        band = max(bands, key=lambda group: len({index for index, *_ in group}))
        if len({index for index, *_ in band}) < max(3, (len(paths) + 3) // 4):
            return None, "no stable subtitle position found"

        top = min(row[2] for row in band)
        bottom = max(row[3] for row in band)
        nearby = []
        for other in bands:
            if len({index for index, *_ in other}) < 2:
                continue
            other_top = min(row[2] for row in other)
            other_bottom = max(row[3] for row in other)
            if other_top > bottom + 0.05 or other_bottom < top - 0.05:
                return None, "text appears in multiple subtitle positions"
            nearby.extend(other)
        top = max(0.0, min(row[2] for row in nearby) - 0.05)
        bottom = min(1.0, max(row[3] for row in nearby) + 0.05)
        return (0.0, top, 1.0, bottom - top), None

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
            recognized, metadata, provider_warnings = self._recognize_vision(
                paths, cropped=bool(self.config.ocr_region),
            )
            warnings.extend(provider_warnings)

        by_frame = {index: result for index, result in zip(selected, recognized) if result is not None}
        frame_results = [
            by_frame[representative] | {"frame_index": index, "timestamp_s": round(index * interval_s, 3),
                                       "path": frame_paths[index]}
            for index, representative in enumerate(representatives) if representative in by_frame
        ]
        metadata.update(sampled_frame_count=len(frame_paths), recognition_frame_count=len(by_frame))
        if self.config.ocr_region:
            metadata["region"] = self.config.ocr_region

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
