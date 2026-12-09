from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from .config import AnalysisConfig
from .utils import run_command


class ASRService:
    def __init__(self, config: AnalysisConfig):
        self.config = config

    def transcribe(self, audio_path: Path | None, output_dir: Path) -> tuple[list[dict], dict, list[str]]:
        warnings: list[str] = []
        backend = self.config.asr_backend
        if backend == "none" or self.config.asr_policy == "never":
            return [], {"backend": "none", "status": "disabled"}, warnings
        if audio_path is None:
            warnings.append("ASR skipped because the video has no extractable audio stream")
            return [], {"backend": backend, "status": "no_audio"}, warnings
        command = shutil.which(self.config.asr_command)
        if not command:
            warnings.append(
                f"ASR skipped because command '{self.config.asr_command}' is not installed"
            )
            return [], {"backend": backend, "status": "tool_missing"}, warnings

        output_dir.mkdir(parents=True, exist_ok=True)
        result_path = output_dir / f"{audio_path.stem}.json"
        if backend == "whisper.cpp":
            return self._transcribe_cpp(command, audio_path, result_path)

        argv = [
            command,
            str(audio_path),
            "--model",
            self.config.asr_model,
            "--task",
            "transcribe",
            "--output_format",
            "json",
            "--output_dir",
            str(output_dir),
            "--word_timestamps",
            "True",
            "--verbose",
            "False",
        ]
        if self.config.asr_language and self.config.asr_language.lower() != "auto":
            argv.extend(["--language", self.config.asr_language])
        completed = run_command(
            argv,
            timeout_s=self.config.command_timeout_s,
            check=False,
        )
        if completed.returncode != 0 or not result_path.exists():
            detail = (completed.stderr or completed.stdout).strip()[-1000:]
            warnings.append(f"Whisper ASR failed: {detail or 'no JSON result was produced'}")
            return [], {"backend": "whisper", "status": "failed"}, warnings

        payload = json.loads(result_path.read_text(encoding="utf-8"))
        segments: list[dict] = []
        for raw in payload.get("segments", []):
            text = str(raw.get("text", "")).strip()
            if not text:
                continue
            words: list[dict] = []
            for word in raw.get("words", []) or []:
                word_text = str(word.get("word", "")).strip()
                if not word_text:
                    continue
                words.append(
                    {
                        "start_s": round(float(word.get("start", raw.get("start", 0))), 3),
                        "end_s": round(float(word.get("end", raw.get("end", 0))), 3),
                        "text": word_text,
                        "probability": word.get("probability"),
                    }
                )
            segments.append(
                {
                    "start_s": round(float(raw.get("start", 0)), 3),
                    "end_s": round(float(raw.get("end", 0)), 3),
                    "text": text,
                    "source": "asr",
                    "confidence": raw.get("avg_logprob"),
                    "no_speech_probability": raw.get("no_speech_prob"),
                    "words": words,
                }
            )
        metadata = {
            "backend": "whisper",
            "status": "completed",
            "model": self.config.asr_model,
            "requested_language": self.config.asr_language,
            "detected_language": payload.get("language"),
            "result_path": result_path,
            "segment_count": len(segments),
        }
        return segments, metadata, warnings

    def _transcribe_cpp(
        self, command: str, audio_path: Path, result_path: Path
    ) -> tuple[list[dict], dict, list[str]]:
        metadata: dict = {"backend": "whisper.cpp"}
        model = self.config.whisper_cpp_model
        if not model or not Path(model).is_file():
            metadata["status"] = "model_missing"
            return [], metadata, ["Whisper.cpp ASR requires a local model file in WHISPER_CPP_MODEL"]

        language = (self.config.asr_language or "auto").lower()
        completed = run_command(
            [
                command,
                "-m", model,
                "-f", str(audio_path),
                "-l", language,
                "-ojf",
                "-of", str(result_path.with_suffix("")),
            ],
            timeout_s=self.config.command_timeout_s,
            check=False,
        )
        if completed.returncode != 0 or not result_path.is_file():
            detail = (completed.stderr or completed.stdout).strip()[-1000:]
            metadata["status"] = "failed"
            return [], metadata, [f"Whisper.cpp ASR failed: {detail or 'no JSON result was produced'}"]

        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            metadata["status"] = "failed"
            return [], metadata, [f"Whisper.cpp ASR produced invalid JSON: {exc}"]

        segments: list[dict] = []
        for entry in payload["transcription"]:
            text = entry["text"].strip()
            if not text:
                continue
            offsets = entry["offsets"]
            words: list[dict] = []
            for token in entry.get("tokens", []):
                token_text = token["text"].strip()
                token_offsets = token.get("offsets")
                if not token_text or token_text.startswith("[_") or not token_offsets:
                    continue
                if not offsets["from"] <= token_offsets["from"] < token_offsets["to"] <= offsets["to"]:
                    continue
                words.append(
                    {
                        "start_s": token_offsets["from"] / 1000,
                        "end_s": token_offsets["to"] / 1000,
                        "text": token_text,
                        "probability": token.get("p"),
                    }
                )
            segments.append(
                {
                    "start_s": offsets["from"] / 1000,
                    "end_s": offsets["to"] / 1000,
                    "text": text,
                    "source": "asr",
                    "words": words,
                }
            )

        gpu = re.search(r"whisper_backend_init_gpu:\s+using ([^\r\n]+?) backend\b", completed.stderr)
        device = gpu[1].lower() if gpu else None
        if "whisper_backend_init_gpu: no GPU found" in completed.stderr or (
            "whisper_backend_init_gpu: failed to initialize" in completed.stderr
        ):
            device = "cpu"
        elif device and device.startswith("mtl"):
            device = "metal"
        metadata.update(
            status="completed",
            device=device,
            model=payload["model"]["type"],
            requested_language=self.config.asr_language,
            detected_language=payload["result"]["language"],
            result_path=result_path,
            segment_count=len(segments),
        )
        return segments, metadata, []

