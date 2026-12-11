from __future__ import annotations

import json
import re
import tempfile
from fractions import Fraction
from pathlib import Path

from .config import AnalysisConfig
from .utils import ensure_tool, md5_file, run_command


_TIMESTAMP_RE = re.compile(
    r"^\s*(?P<start>(?:\d+:)?\d{2}:\d{2}[.,]\d{3})\s*-->\s*"
    r"(?P<end>(?:\d+:)?\d{2}:\d{2}[.,]\d{3})(?=\s|$)"
)
_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]+\}")
_AUDIO_TIMESTAMP_SYNC = "async=1:first_pts=0:min_hard_comp=0.001"


def _float(value: object, default: float | None = None) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _int(value: object, default: int | None = None) -> int | None:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _fps(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _seconds(value: str) -> float:
    parts = value.replace(",", ".").split(":")
    minutes, seconds = parts[-2:]
    hours = int(parts[0]) if len(parts) == 3 else 0
    return round(hours * 3600 + int(minutes) * 60 + float(seconds), 3)


def _clean_subtitle_text(lines: list[str]) -> str:
    text = " ".join(line.strip() for line in lines if line.strip())
    text = _TAG_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_subtitle_file(path: Path, source: str, stream_index: int) -> list[dict]:
    content = path.read_text(encoding="utf-8-sig", errors="replace").replace("\r\n", "\n")
    lines = content.split("\n")
    segments: list[dict] = []
    index = 0
    while index < len(lines):
        match = _TIMESTAMP_RE.search(lines[index])
        if not match:
            index += 1
            continue
        start_s = _seconds(match.group("start"))
        end_s = _seconds(match.group("end"))
        index += 1
        text_lines: list[str] = []
        while index < len(lines) and lines[index].strip():
            text_lines.append(lines[index])
            index += 1
        text = _clean_subtitle_text(text_lines)
        if text:
            segments.append(
                {
                    "start_s": start_s,
                    "end_s": end_s,
                    "text": text,
                    "source": source,
                    "stream_index": stream_index,
                    "confidence": None,
                }
            )
    return segments


class FFmpegService:
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.ffmpeg = ensure_tool(config.ffmpeg_command)
        self.ffprobe = ensure_tool(config.ffprobe_command)

    def probe(self, video_path: Path) -> dict:
        completed = run_command(
            [
                self.ffprobe,
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-print_format",
                "json",
                str(video_path),
            ],
            timeout_s=self.config.command_timeout_s,
        )
        raw = json.loads(completed.stdout)
        fmt = raw.get("format", {})
        streams = raw.get("streams", [])
        video_streams: list[dict] = []
        audio_streams: list[dict] = []
        subtitle_streams: list[dict] = []
        for stream in streams:
            kind = stream.get("codec_type")
            common = {
                "index": _int(stream.get("index")),
                "codec_name": stream.get("codec_name"),
                "codec_long_name": stream.get("codec_long_name"),
                "duration_s": _float(stream.get("duration")),
                "bit_rate": _int(stream.get("bit_rate")),
                "language": stream.get("tags", {}).get("language"),
                "title": stream.get("tags", {}).get("title"),
            }
            if kind == "video":
                rotation = stream.get("tags", {}).get("rotate")
                if rotation is None:
                    for side_data in stream.get("side_data_list", []):
                        if "rotation" in side_data:
                            rotation = side_data.get("rotation")
                            break
                video_streams.append(
                    common
                    | {
                        "width": _int(stream.get("width")),
                        "height": _int(stream.get("height")),
                        "pix_fmt": stream.get("pix_fmt"),
                        "fps": _fps(stream.get("avg_frame_rate")) or _fps(stream.get("r_frame_rate")),
                        "avg_frame_rate": stream.get("avg_frame_rate"),
                        "r_frame_rate": stream.get("r_frame_rate"),
                        "frame_count": _int(stream.get("nb_frames")),
                        "rotation": _float(rotation, 0.0),
                        "color_space": stream.get("color_space"),
                        "color_transfer": stream.get("color_transfer"),
                    }
                )
            elif kind == "audio":
                audio_streams.append(
                    common
                    | {
                        "sample_rate": _int(stream.get("sample_rate")),
                        "channels": _int(stream.get("channels")),
                        "channel_layout": stream.get("channel_layout"),
                    }
                )
            elif kind == "subtitle":
                subtitle_streams.append(common)
        duration_s = _float(fmt.get("duration"))
        if duration_s is None:
            durations = [stream.get("duration_s") for stream in video_streams + audio_streams]
            duration_s = max((value for value in durations if value is not None), default=0.0)
        return {
            "format_name": fmt.get("format_name"),
            "format_long_name": fmt.get("format_long_name"),
            "duration_s": round(duration_s or 0.0, 3),
            "start_time_s": _float(fmt.get("start_time"), 0.0),
            "size_bytes": _int(fmt.get("size")),
            "bit_rate": _int(fmt.get("bit_rate")),
            "tags": fmt.get("tags", {}),
            "video_streams": video_streams,
            "audio_streams": audio_streams,
            "subtitle_streams": subtitle_streams,
        }

    def extract_audio(
        self, video_path: Path, output_path: Path, *, sample_rate: int = 16000, channels: int = 1
    ) -> Path | None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        completed = run_command(
            [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(video_path),
                "-map",
                "0:a:0?",
                "-vn",
                "-ac",
                str(channels),
                # WAV timing is determined by sample count. Preserve gaps and
                # remove overlaps using the source presentation timestamps.
                "-af",
                f"aresample={sample_rate}:{_AUDIO_TIMESTAMP_SYNC}",
                "-c:a",
                "pcm_s16le",
                str(output_path),
            ],
            timeout_s=self.config.command_timeout_s,
            check=False,
        )
        if completed.returncode != 0 or not output_path.exists() or output_path.stat().st_size <= 44:
            output_path.unlink(missing_ok=True)
            return None
        return output_path

    def has_audio_timestamp_discontinuity(self, video_path: Path, sample_rate: int) -> bool:
        completed = run_command(
            [
                self.ffprobe, "-v", "error", "-select_streams", "a:0", "-show_frames",
                "-show_entries", "frame=best_effort_timestamp_time,nb_samples", "-of", "json",
                str(video_path),
            ],
            timeout_s=self.config.command_timeout_s,
        )
        previous_end = None
        for frame in json.loads(completed.stdout).get("frames", []):
            start = _float(frame.get("best_effort_timestamp_time"))
            samples = _int(frame.get("nb_samples"))
            if start is None or not samples:
                previous_end = None
                continue
            if previous_end is not None and abs(start - previous_end) > 0.02:
                return True
            previous_end = start + samples / sample_rate
        return False

    def synchronized_playback(self, video_path: Path, output_path: Path, video_codec: str) -> Path:
        if output_path.is_file():
            return output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output_path.parent) as temporary:
            rendition = Path(temporary) / output_path.name
            run_command(
                [
                    self.ffmpeg, "-v", "error", "-nostdin", "-i", str(video_path),
                    "-map", "0:v:0", "-map", "0:a:0",
                    "-c:v", "copy" if video_codec == "h264" else "libx264",
                    "-af", f"aresample={_AUDIO_TIMESTAMP_SYNC}",
                    "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
                    str(rendition),
                ],
                timeout_s=self.config.command_timeout_s,
            )
            rendition.replace(output_path)
        return output_path

    def crop_panels(
        self, video_path: Path, output_dir: Path, regions: list[tuple[int, int, int, int]],
    ) -> list[Path]:
        split_labels = [f"[panel{i}]" for i in range(len(regions))]
        filters = [f"[0:v:0]split={len(regions)}{''.join(split_labels)}"]
        outputs = [output_dir / f"panel-{i + 1}.mp4" for i in range(len(regions))]
        maps = []
        for i, ((x, y, width, height), output) in enumerate(zip(regions, outputs)):
            filters.append(f"{split_labels[i]}crop={width}:{height}:{x}:{y}:exact=1[crop{i}]")
            maps.extend([
                "-map", f"[crop{i}]", "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "12",
                "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-threads:v", "1", str(output),
            ])
        run_command([
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2",
            "-filter_complex_threads", "1", "-i", str(video_path), "-filter_complex", ";".join(filters), *maps,
        ], timeout_s=self.config.command_timeout_s)
        return outputs

    def extract_frames(
        self,
        video_path: Path,
        output_dir: Path,
        *,
        fps: float,
        prefix: str,
        region: tuple[float, float, float, float] | None = None,
    ) -> list[Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        pattern = output_dir / f"{prefix}_%08d.jpg"
        run_command(
            [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-y",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-vf",
                f"fps={fps},{self._jpeg_filter(region)}",
                "-q:v",
                str(self.config.jpeg_quality),
                str(pattern),
            ],
            timeout_s=self.config.command_timeout_s,
        )
        return sorted(output_dir.glob(f"{prefix}_*.jpg"))

    def extract_first_frame(self, video_path: Path, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output_path.parent) as temporary:
            image = Path(temporary) / output_path.name
            run_command(
                [
                    self.ffmpeg, "-v", "error", "-nostdin", "-i", str(video_path),
                    "-map", "0:V:0", "-frames:v", "1", "-vf", self._jpeg_filter(),
                    "-q:v", str(self.config.jpeg_quality), "-update", "1", str(image),
                ],
                timeout_s=self.config.command_timeout_s,
            )
            if image.is_file():
                image.replace(output_path)

    def _jpeg_filter(self, region: tuple[float, float, float, float] | None = None) -> str:
        scale = f"scale={self.config.image_width}:-2:flags=lanczos"
        if region is None:
            return scale
        x, y, width, height = region
        return f"crop=iw*{width}:ih*{height}:iw*{x}:ih*{y},{scale}"

    def extract_rgb_samples(self, video_path: Path, *, fps: float, stride: int, size: int,
                            preserve_aspect: bool = False) -> bytes:
        # Select after the same fps filter as the analysis pipeline so frame indices retain their timestamps.
        scale = f"scale={size}:{size}:flags=bilinear"
        if preserve_aspect:
            scale = (
                f"scale=w='if(gte(dar,1),{size},max(1,round({size}*dar)))'"
                f":h='if(gte(dar,1),max(1,round({size}/dar)),{size})':flags=bilinear,"
                f"setsar=1,format=rgb24,pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
            )
        filters = f"fps={fps},select=not(mod(n\\,{stride})),{scale},format=rgb24"
        return run_command(
            [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "2", "-i", str(video_path),
             "-map", "0:v:0", "-vf", filters, "-fps_mode", "passthrough", "-threads:v", "1",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
            timeout_s=self.config.command_timeout_s, text=False,
        ).stdout

    def extract_analysis_frames(
        self,
        video_path: Path,
        frames_dir: Path,
        *,
        visual_fps: float,
        ocr_fps: float | None = None,
        ocr_region: tuple[float, float, float, float] | None = None,
    ) -> tuple[list[dict], list[Path]]:
        visual_dir = frames_dir / "visual"
        visual_dir.mkdir(parents=True, exist_ok=True)
        ocr_dir = frames_dir / "ocr"
        visual_input = "[0:v:0]"
        filters = []
        if ocr_fps is not None:
            ocr_dir.mkdir(parents=True, exist_ok=True)
            filters.append("[0:v:0]split=2[visual_input][ocr_input]")
            filters.append(f"[ocr_input]fps={ocr_fps},{self._jpeg_filter(ocr_region)}[ocr_jpeg]")
            visual_input = "[visual_input]"
        filters.extend([
            f"{visual_input}fps={visual_fps},split=2[visual_frames][hash_frames]",
            f"[visual_frames]{self._jpeg_filter()}[visual_jpeg]",
            "[hash_frames]scale=9:8:flags=lanczos,format=gray[hash_pixels]",
        ])
        quality = str(self.config.jpeg_quality)
        command = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-filter_complex_threads", "1", "-i", str(video_path),
            "-filter_complex", ";".join(filters),
            "-map", "[visual_jpeg]", "-threads:v", "1", "-q:v", quality, str(visual_dir / "visual_%08d.jpg"),
        ]
        if ocr_fps is not None:
            command.extend([
                "-map", "[ocr_jpeg]", "-threads:v", "1", "-q:v", quality, str(ocr_dir / "ocr_%08d.jpg"),
            ])
        command.extend(["-map", "[hash_pixels]", "-threads:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"])
        completed = run_command(command, timeout_s=self.config.command_timeout_s, text=False)
        visual_paths = sorted(visual_dir.glob("visual_*.jpg"))
        ocr_paths = sorted(ocr_dir.glob("ocr_*.jpg")) if ocr_fps is not None else []
        return self._frame_fingerprints(completed.stdout, visual_paths, visual_fps), ocr_paths

    @staticmethod
    def _dhash(raw: bytes, mirrored: bool = False) -> str:
        if len(raw) != 72:
            raise ValueError("dHash input must be a 9x8 grayscale frame")
        value = 0
        bit_index = 0
        for row_number in range(8):
            row = list(raw[row_number * 9 : (row_number + 1) * 9])
            if mirrored:
                row.reverse()
            for column in range(8):
                if row[column] > row[column + 1]:
                    value |= 1 << bit_index
                bit_index += 1
        return f"{value:016x}"

    def visual_fingerprints(self, video_path: Path, frame_paths: list[Path], fps: float) -> list[dict]:
        completed = run_command(
            [
                self.ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                str(video_path),
                "-map",
                "0:v:0",
                "-vf",
                f"fps={fps},scale=9:8:flags=lanczos,format=gray",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "pipe:1",
            ],
            timeout_s=self.config.command_timeout_s,
            text=False,
        )
        return self._frame_fingerprints(completed.stdout, frame_paths, fps)

    def _frame_fingerprints(self, raw: bytes, frame_paths: list[Path], fps: float) -> list[dict]:
        raw_count = len(raw) // 72
        count = min(raw_count, len(frame_paths))
        frames: list[dict] = []
        for index in range(count):
            pixels = raw[index * 72 : (index + 1) * 72]
            path = frame_paths[index]
            frames.append(
                {
                    "frame_index": index,
                    "timestamp_s": round(index / fps, 3),
                    "path": path,
                    "exact_md5": md5_file(path),
                    "dhash64": self._dhash(pixels),
                    "mirror_dhash64": self._dhash(pixels, mirrored=True),
                }
            )
        return frames

    def extract_embedded_subtitles(
        self, video_path: Path, media: dict, output_dir: Path
    ) -> tuple[list[dict], list[Path], list[str]]:
        output_dir.mkdir(parents=True, exist_ok=True)
        all_segments: list[dict] = []
        artifacts: list[Path] = []
        warnings: list[str] = []
        for stream in media.get("subtitle_streams", []):
            stream_index = stream.get("index")
            if stream_index is None:
                continue
            output = output_dir / f"subtitle_stream_{stream_index}.vtt"
            completed = run_command(
                [
                    self.ffmpeg,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(video_path),
                    "-map",
                    f"0:{stream_index}",
                    "-c:s",
                    "webvtt",
                    str(output),
                ],
                timeout_s=self.config.command_timeout_s,
                check=False,
            )
            if completed.returncode != 0 or not output.exists():
                warnings.append(f"subtitle stream {stream_index} could not be converted to WebVTT")
                continue
            artifacts.append(output)
            segments = parse_subtitle_file(output, "embedded_subtitle", stream_index)
            for segment in segments:
                segment["language"] = stream.get("language")
            all_segments.extend(segments)
        all_segments.sort(key=lambda item: (item["start_s"], item["end_s"]))
        return all_segments, artifacts, warnings
