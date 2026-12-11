from __future__ import annotations

import math
import shutil
import tempfile
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

from . import __version__
from .asr_service import ASRService
from .audio_bgm import detect_bgm
from .audio_separation import separate_dialogue
from .config import AnalysisConfig, parse_ocr_region, sscd_dimensions
from .errors import VideoDataError
from .ffmpeg_service import FFmpegService
from .ocr_service import OCRService
from .utils import (
    atomic_write_json,
    normalize_text,
    now_iso,
    relative_path,
    sha256_file,
    simhash64,
    tool_version,
    unique_preserving_order,
)
from .vision_ocr import vision_ocr_available


def _coverage(segments: list[dict], duration_s: float) -> dict:
    if duration_s <= 0 or not segments:
        return {"covered_s": 0.0, "ratio": 0.0}
    intervals = sorted(
        (
            max(0.0, float(segment["start_s"])),
            min(duration_s, float(segment["end_s"])),
        )
        for segment in segments
        if float(segment["end_s"]) > float(segment["start_s"])
    )
    merged: list[list[float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    covered = sum(end - start for start, end in merged)
    return {"covered_s": round(covered, 3), "ratio": round(min(1.0, covered / duration_s), 6)}


def _build_text_timeline(
    subtitle_segments: list[dict], asr_segments: list[dict], ocr_segments: list[dict]
) -> list[dict]:
    source_prefix = {"embedded_subtitle": "sub", "asr": "asr", "ocr": "ocr"}
    priority = {"embedded_subtitle": 0, "asr": 1, "ocr": 2}
    timeline = subtitle_segments + asr_segments + ocr_segments
    timeline.sort(
        key=lambda item: (
            float(item["start_s"]),
            priority.get(item.get("source", ""), 99),
            float(item["end_s"]),
        )
    )
    counters: dict[str, int] = {}
    for segment in timeline:
        source = segment.get("source", "text")
        counters[source] = counters.get(source, 0) + 1
        segment["id"] = f"{source_prefix.get(source, 'txt')}-{counters[source]:06d}"
        segment["normalized_text"] = normalize_text(str(segment.get("text", "")))
    return timeline


def _build_text_windows(
    timeline: list[dict], duration_s: float, window_s: float, stride_s: float
) -> list[dict]:
    if duration_s <= 0:
        return []
    starts: list[float] = []
    current = 0.0
    while current < duration_s:
        starts.append(current)
        current += stride_s
    windows: list[dict] = []
    for index, start in enumerate(starts):
        end = min(duration_s, start + window_s)
        overlapping = [
            segment
            for segment in timeline
            if float(segment["end_s"]) > start and float(segment["start_s"]) < end
        ]
        texts = [str(segment["text"]).strip() for segment in overlapping if str(segment["text"]).strip()]
        text = "\n".join(texts)
        windows.append(
            {
                "window_index": index,
                "start_s": round(start, 3),
                "end_s": round(end, 3),
                "text": text,
                "normalized_text": normalize_text(text),
                "char_simhash64": simhash64(text),
                "sources": unique_preserving_order(
                    str(segment.get("source", "unknown")) for segment in overlapping
                ),
                "segment_ids": [segment["id"] for segment in overlapping],
            }
        )
    return windows


def _make_paths_relative(value, root: Path):
    if isinstance(value, Path):
        return relative_path(value, root)
    if isinstance(value, dict):
        return {key: _make_paths_relative(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [_make_paths_relative(item, root) for item in value]
    return value


class VideoAnalysisPipeline:
    def __init__(self, config: AnalysisConfig | None = None):
        self.config = config or AnalysisConfig.from_env()
        self.config.validate()

    def analyze(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        job_id: str | None = None,
    ) -> dict:
        output_dir = output_dir.resolve()
        if self.config.keep_frames:
            return self._analyze(video_path, output_dir, output_dir / "frames", job_id)
        with tempfile.TemporaryDirectory(prefix="video-analysis-frames-") as scratch:
            return self._analyze(video_path, output_dir, Path(scratch), job_id)

    def _analyze(self, video_path: Path, output_dir: Path, frames_dir: Path, job_id: str | None) -> dict:
        video_path = video_path.resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        job_id = job_id or uuid.uuid4().hex
        started_at = now_iso()
        total_started = time.perf_counter()
        timings: dict[str, float] = {}
        ffmpeg = FFmpegService(self.config)
        stage = time.perf_counter()
        media = ffmpeg.probe(video_path)
        timings["probe_s"] = round(time.perf_counter() - stage, 3)
        if not media["video_streams"]:
            raise ValueError("input file has no video stream")
        duration_s = float(media.get("duration_s") or 0.0)

        ocr_interval = (
            self.config.ocr_scan_interval_s
            if self.config.ocr_region and self.config.ocr_region != "auto"
            else self.config.ocr_interval_s
        )
        sample_rate = media["audio_streams"][0]["sample_rate"] if media["audio_streams"] else None
        audio_discontinuity = None
        audio_timing_warning = None
        audio_timings: dict[str, float] = {}
        visual_timings: dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=2) as executor:
            audio = executor.submit(
                copy_context().run, self._analyze_audio, ffmpeg, video_path, output_dir, media, audio_timings,
            )
            visual = executor.submit(
                copy_context().run, self._analyze_visual, ffmpeg, video_path, frames_dir, ocr_interval, visual_timings,
            )
            stage = time.perf_counter()
            source_sha256 = sha256_file(video_path)
            timings["source_hash_s"] = round(time.perf_counter() - stage, 3)
            if sample_rate and self.config.extract_audio_track:
                stage = time.perf_counter()
                try:
                    audio_discontinuity = ffmpeg.has_audio_timestamp_discontinuity(video_path, sample_rate)
                except (VideoDataError, ValueError) as exc:
                    audio_timing_warning = f"audio timeline could not be checked: {exc}"
                timings["audio_timing_check_s"] = round(time.perf_counter() - stage, 3)
            audio_path, subtitle_artifacts, subtitle_segments, asr_segments, asr_metadata, warnings = audio.result()
            visual_frames, ocr_frames, ocr_segments, ocr_metadata, ocr_warnings = visual.result()
        if audio_path and audio_discontinuity is not None:
            media["audio_timeline_discontinuity"] = audio_discontinuity
        if audio_path and audio_timing_warning:
            warnings.append(audio_timing_warning)
        timings.update(audio_timings)
        timings.update(visual_timings)
        warnings.extend(ocr_warnings)

        timeline = _build_text_timeline(subtitle_segments, asr_segments, ocr_segments)
        text_enabled = self.config.extract_embedded_subtitles or not (
            self.config.asr_backend == self.config.ocr_backend == "none"
        )
        windows = _build_text_windows(
            timeline,
            duration_s,
            self.config.text_window_s,
            self.config.text_stride_s,
        ) if text_enabled else []

        expected_visual = math.ceil(duration_s * self.config.visual_fps) if duration_s > 0 else 0
        expected_ocr = math.ceil(duration_s / ocr_interval) if duration_s > 0 and self.config.ocr_backend != "none" else 0
        if expected_visual and len(visual_frames) < max(1, expected_visual - 1):
            warnings.append(
                f"visual frame coverage is lower than expected ({len(visual_frames)}/{expected_visual})"
            )

        if not self.config.keep_frames:
            for frame in visual_frames + ocr_frames:
                frame["path"] = None

        manifest = {
            "schema_version": "1.0.0",
            "service_version": __version__,
            "job_id": job_id,
            "status": "completed",
            "started_at": started_at,
            "completed_at": now_iso(),
            "source": {
                "filename": video_path.name,
                "size_bytes": video_path.stat().st_size,
                "sha256": source_sha256,
                "media_version_key": source_sha256,
            },
            "media": media,
            "configuration": self.config.to_dict(),
            "tools": {
                "ffmpeg": tool_version(self.config.ffmpeg_command),
                "ffprobe": tool_version(self.config.ffprobe_command),
                "whisper_command": shutil.which(self.config.asr_command) if self.config.asr_backend != "none" else None,
                "vision_ocr": self.config.ocr_backend == "vision" and vision_ocr_available(),
            },
            "artifacts": {
                "audio_wav": audio_path,
                "embedded_subtitles": subtitle_artifacts,
                "visual_frames_dir": output_dir / "frames" / "visual" if self.config.keep_frames else None,
                "ocr_frames_dir": output_dir / "frames" / "ocr" if self.config.keep_frames and ocr_frames else None,
            },
            "visual": {
                "sampling_fps": self.config.visual_fps,
                "frame_count": len(visual_frames),
                "frames": visual_frames,
                "descriptor_generation": {
                    "status": "not_generated",
                    "recommended_model": "Meta SSCD",
                    "expected_dimensions": sscd_dimensions(),
                    "storage_dtype": "float32",
                    "note": "The Milvus search service can generate SSCD and ISC21 descriptors at indexing or query time.",
                },
            },
            "subtitles": {
                "segment_count": len(subtitle_segments),
                "segments": subtitle_segments,
            },
            "asr": asr_metadata | {"segments": asr_segments},
            "ocr": ocr_metadata | {"frames": ocr_frames, "segments": ocr_segments},
            "text_timeline": timeline,
            "text_windows": {
                "window_s": self.config.text_window_s,
                "stride_s": self.config.text_stride_s,
                "count": len(windows),
                "windows": windows,
            },
            "coverage": {
                "visual": {
                    "expected_frame_count": expected_visual,
                    "actual_frame_count": len(visual_frames),
                    "ratio": round(len(visual_frames) / expected_visual, 6) if expected_visual else 0.0,
                },
                "ocr": {
                    "expected_frame_count": expected_ocr,
                    "actual_frame_count": len(ocr_frames),
                    "ratio": round(len(ocr_frames) / expected_ocr, 6) if expected_ocr else 0.0,
                },
                "text_all": _coverage(timeline, duration_s),
                "subtitles": _coverage(subtitle_segments, duration_s),
                "asr": _coverage(asr_segments, duration_s),
                "ocr": _coverage(ocr_segments, duration_s),
            },
            "comparison_contract": {
                "visual_candidate_inputs": [
                    "visual.frames[].dhash64",
                    "visual.frames[].mirror_dhash64",
                    "artifacts.visual_frames_dir (for SSCD descriptors)",
                ],
                "text_candidate_inputs": [
                    "text_timeline[]",
                    "text_windows.windows[].normalized_text",
                    "text_windows.windows[].char_simhash64",
                ],
                "alignment_fields": [
                    "visual.frames[].timestamp_s",
                    "text_timeline[].start_s",
                    "text_timeline[].end_s",
                    "asr.segments[].words[]",
                ],
            },
            "warnings": warnings,
            "timings": timings,
        }
        timings["total_s"] = round(time.perf_counter() - total_started, 3)
        manifest = _make_paths_relative(manifest, output_dir)
        atomic_write_json(output_dir / "manifest.json", manifest)
        return manifest

    def _analyze_audio(
        self, ffmpeg: FFmpegService, video_path: Path, output_dir: Path, media: dict, timings: dict[str, float],
    ) -> tuple[Path | None, list[Path], list[dict], list[dict], dict, list[str]]:
        warnings: list[str] = []
        stage = time.perf_counter()
        subtitle_segments: list[dict] = []
        subtitle_artifacts: list[Path] = []
        if self.config.extract_embedded_subtitles and media.get("subtitle_streams"):
            subtitle_segments, subtitle_artifacts, subtitle_warnings = ffmpeg.extract_embedded_subtitles(
                video_path, media, output_dir / "subtitles"
            )
            warnings.extend(subtitle_warnings)
        timings["subtitles_s"] = round(time.perf_counter() - stage, 3)

        stage = time.perf_counter()
        audio_path = None
        if self.config.extract_audio_track:
            audio_path = ffmpeg.extract_audio(video_path, output_dir / "audio" / "mono_16k.wav")
            if audio_path is None and media.get("audio_streams"):
                warnings.append("audio stream was reported but could not be extracted")
        timings["audio_extract_s"] = round(time.perf_counter() - stage, 3)

        if self.config.asr_backend == "none" or self.config.asr_policy == "never":
            metadata = {"backend": self.config.asr_backend, "status": "disabled", "segment_count": 0}
            return audio_path, subtitle_artifacts, subtitle_segments, [], metadata, warnings

        run_asr = self.config.asr_policy == "always" or (
            self.config.asr_policy == "if_no_subtitle" and not subtitle_segments
        )
        separation = None
        detection = None
        asr_audio = audio_path
        can_transcribe = run_asr and audio_path is not None
        separate_bgm = self.config.asr_separate_bgm
        if can_transcribe and self.config.asr_auto_bgm and not separate_bgm:
            stage = time.perf_counter()
            try:
                detection = detect_bgm(audio_path, Path(self.config.asr_bgm_model_dir))
                separate_bgm = detection["status"] == "overlap"
            except (ImportError, OSError, EOFError, RuntimeError, ValueError, wave.Error) as exc:
                detection = {"status": "fallback_original"}
                warnings.append(f"BGM detection failed, using original audio: {exc}")
            timings["bgm_detection_s"] = round(time.perf_counter() - stage, 3)
        if can_transcribe and separate_bgm:
            stage = time.perf_counter()
            model = Path(self.config.asr_separation_model)
            separation = {"model": model.name, "status": "completed"}
            try:
                asr_audio = separate_dialogue(
                    ffmpeg, video_path, audio_path, output_dir / "audio" / "dialogue_16k.wav", model
                )
                separation["audio_path"] = asr_audio
            except (ImportError, OSError, EOFError, RuntimeError, ValueError, wave.Error) as exc:
                separation["status"] = "fallback_original"
                warnings.append(f"BGM separation failed, using original audio: {exc}")
            timings["bgm_separation_s"] = round(time.perf_counter() - stage, 3)

        stage = time.perf_counter()
        if run_asr:
            asr_segments, asr_metadata, asr_warnings = ASRService(self.config).transcribe(
                asr_audio, output_dir / "asr"
            )
            warnings.extend(asr_warnings)
            if detection is not None:
                asr_metadata["bgm_detection"] = detection
            if separation:
                asr_metadata["bgm_separation"] = separation
        else:
            asr_segments = []
            asr_metadata = {
                "backend": self.config.asr_backend,
                "status": "disabled_by_policy" if self.config.asr_policy == "never" else "skipped_embedded_subtitle",
                "segment_count": 0,
            }
        timings["asr_s"] = round(time.perf_counter() - stage, 3)
        return audio_path, subtitle_artifacts, subtitle_segments, asr_segments, asr_metadata, warnings

    def _analyze_visual(
        self, ffmpeg: FFmpegService, video_path: Path, frames_dir: Path, ocr_interval: float, timings: dict[str, float],
    ) -> tuple[list[dict], list[dict], list[dict], dict, list[str]]:
        ocr_enabled = self.config.ocr_backend != "none"
        auto_region = ocr_enabled and self.config.ocr_region == "auto"
        region = (
            parse_ocr_region(self.config.ocr_region)
            if ocr_enabled and self.config.ocr_region and not auto_region
            else None
        )
        stage = time.perf_counter()
        visual_frames, ocr_paths = ffmpeg.extract_analysis_frames(
            video_path, frames_dir, visual_fps=self.config.visual_fps,
            ocr_fps=1.0 / ocr_interval if ocr_enabled and not auto_region else None, ocr_region=region,
        )
        timings["visual_extract_s"] = round(time.perf_counter() - stage, 3)

        if not ocr_enabled:
            return visual_frames, [], [], {"backend": "none", "status": "disabled"}, []

        stage = time.perf_counter()
        warnings = []
        ocr_config = self.config
        detection = {}
        if auto_region:
            detection_started = time.perf_counter()
            region, detection = self._detect_ocr_region(ffmpeg, visual_frames)
            timings["ocr_region_detect_s"] = round(time.perf_counter() - detection_started, 3)
            if region is None:
                warnings.append(f"Automatic subtitle crop used full frames: {detection['fallback_reason']}")
            resolved = ",".join(f"{value:.6f}" for value in region) if region else None
            ocr_config = replace(self.config, ocr_region=resolved)
            ocr_paths = ffmpeg.extract_frames(
                video_path, frames_dir / "ocr", fps=1.0 / ocr_interval, prefix="ocr", region=region,
            )
        recognition_started = time.perf_counter()
        ocr_frames, ocr_segments, ocr_metadata, recognition_warnings = OCRService(ocr_config).recognize(
            ocr_paths, ocr_interval,
        )
        timings["ocr_recognize_s"] = round(time.perf_counter() - recognition_started, 3)
        ocr_metadata.update(detection)
        warnings.extend(recognition_warnings)
        timings["ocr_s"] = round(time.perf_counter() - stage, 3)
        return visual_frames, ocr_frames, ocr_segments, ocr_metadata, warnings

    def _detect_ocr_region(
        self, ffmpeg: FFmpegService, visual_frames: list[dict],
    ) -> tuple[tuple[float, float, float, float] | None, dict]:
        sample_count = min(12, len(visual_frames))
        region = None
        reason = "not enough sample frames"
        if sample_count >= 3:
            last = len(visual_frames) - 1
            samples = [visual_frames[round(i * last / (sample_count - 1))]["path"] for i in range(sample_count)]
            reason = "sample frame dimensions unavailable"
            try:
                streams = ffmpeg.probe(samples[0])["video_streams"]
                if streams and streams[0]["width"] and streams[0]["height"]:
                    region, reason = OCRService(self.config).locate_subtitles(
                        samples, streams[0]["width"], streams[0]["height"],
                    )
            except VideoDataError:
                pass
        detection = {"region_mode": "auto", "detection_sample_count": sample_count}
        if region is None:
            detection["fallback_reason"] = reason
        return region, detection
