from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter

from .config import AnalysisConfig, sscd_dimensions
from .errors import CommandError
from .ffmpeg_service import FFmpegService
from .utils import sha256_file

logger = logging.getLogger(__name__)
_VISIBLE_LUMA = [0] * 19 + [255] * 237
_MODEL_MEAN_RGB = (124, 116, 104)


def _crop_and_fit_frame(image, size: int):
    from PIL import Image, ImageOps

    mask = image.convert("L").point(_VISIBLE_LUMA)
    rows = [i for i, coverage in enumerate(mask.resize((1, image.height), Image.Resampling.BOX).tobytes())
            if coverage >= 13]
    columns = [i for i, coverage in enumerate(mask.resize((image.width, 1), Image.Resampling.BOX).tobytes())
               if coverage >= 13]
    if rows and columns:
        left, right = columns[0], columns[-1] + 1
        top, bottom = rows[0], rows[-1] + 1
        if (right - left) * (bottom - top) >= image.width * image.height * .12:
            image = image.crop((left, top, right, bottom))

    fitted = ImageOps.contain(image, (size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), _MODEL_MEAN_RGB)
    canvas.paste(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    return canvas


@dataclass(frozen=True)
class DecodedFrames:
    timestamps: list[float]
    pixels: bytes | bytearray


class SSCDEncoder:
    label = "SSCD"
    batch_size = 16
    query_rotations = 4

    def __init__(self, model_path: Path):
        self.device = os.getenv("SSCD_DEVICE", "cpu")
        self.image_size = int(os.getenv("SSCD_IMAGE_SIZE", "320"))
        self.frame_stride = int(os.getenv("SSCD_FRAME_STRIDE", "1"))
        self.dimensions = sscd_dimensions()
        preprocess = os.getenv("SSCD_PREPROCESS", "square")
        if preprocess not in {"square", "crop_and_fit"}:
            raise ValueError("SSCD_PREPROCESS 必须为 square 或 crop_and_fit")
        self.crop_and_fit = preprocess == "crop_and_fit"
        if not 128 <= self.image_size <= 512 or not 1 <= self.frame_stride <= 4:
            raise ValueError("SSCD_IMAGE_SIZE 应在 128～512，SSCD_FRAME_STRIDE 应在 1～4")
        self.version = sha256_file(model_path)[:16]
        if (self.image_size, self.frame_stride) != (320, 1):
            self.version += f"_rgb{self.image_size}_s{self.frame_stride}"
        if self.dimensions != 512:
            self.version += f"_d{self.dimensions}"
        if self.crop_and_fit:
            self.version += "_cropfit1"
        self._load_model(model_path, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def _load_model(self, model_path: Path, mean: list[float], std: list[float]) -> None:
        import torch
        from PIL import Image

        if self.device not in {"cpu", "mps"}:
            raise ValueError(f"{self.label}_DEVICE 必须为 cpu 或 mps")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(f"{self.label}_DEVICE=mps，但 PyTorch 无法使用 MPS")
        self.torch = torch
        self.image = Image
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.inference_lock = Lock()
        self.mean = torch.tensor(mean, device=self.device).reshape(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).reshape(1, 3, 1, 1)

    def encode(self, job: Path, filename: str, frames: list[dict], fps: float, *, query: bool = False,
               resolve_source=None, video_path: Path | None = None):
        decoded = self.decode(job, filename, frames, fps, query=query, resolve_source=resolve_source, video_path=video_path)
        yield from self.encode_decoded(job, decoded, query=query)

    def decode(self, job: Path, filename: str, frames: list[dict], fps: float, *, query: bool = False,
               resolve_source=None, video_path: Path | None = None) -> DecodedFrames:
        if not frames:
            return DecodedFrames([], b"")
        timestamps = [frame["timestamp_s"] for frame in frames[::self.frame_stride]]
        sample_size = self.image_size * 2 if self.crop_and_fit else self.image_size
        with tempfile.TemporaryDirectory(prefix=f"video-{self.label.lower()}-") as scratch:
            workspace = Path(scratch)
            paths = sorted((job / "output" / "frames" / "visual").glob("visual_*.jpg"))
            raw = None
            if video_path is not None or self.crop_and_fit or len(paths) < len(frames):
                source = video_path if video_path is not None else job / "input" / Path(filename).name
                if not source.is_file() and resolve_source is not None:
                    source = resolve_source(job, workspace / "source") or source
                if not query and not source.is_file():
                    logger.warning("分集 %s 缺少原片或帧图，向量索引仅保留 dHash", job.name)
                    return DecodedFrames([], b"")
                ffmpeg = FFmpegService(AnalysisConfig.from_env())
                try:
                    paths, raw = self._extract_samples(ffmpeg, source, workspace / "frames", fps, len(frames), sample_size)
                except CommandError as exc:
                    if not query:
                        raise
                    logger.warning("%s 抽帧失败，重试一次 job=%s: %s", self.label, job.name, exc)
                    paths, raw = self._extract_samples(ffmpeg, source, workspace / "frames-retry", fps, len(frames),
                                                       sample_size)
            if raw is not None and not self.crop_and_fit:
                return DecodedFrames(timestamps, raw)
            pixels = bytearray()
            if raw is None:
                size = (self.image_size, self.image_size)
                for path in paths[:len(frames):self.frame_stride]:
                    with self.image.open(path) as image:
                        pixels.extend(image.convert("RGB").resize(size, self.image.Resampling.BILINEAR).tobytes())
            else:
                frame_bytes = sample_size ** 2 * 3
                for offset in range(0, len(timestamps) * frame_bytes, frame_bytes):
                    frame = self.image.frombytes("RGB", (sample_size, sample_size), raw[offset:offset + frame_bytes])
                    pixels.extend(_crop_and_fit_frame(frame, self.image_size).tobytes())
            return DecodedFrames(timestamps, pixels)

    def encode_decoded(self, job: Path, decoded: DecodedFrames, *, query: bool = False, upright_only: bool = False,
                       skip_upright: bool = False):
        if not decoded.timestamps:
            return
        rotations = range(int(skip_upright), self.query_rotations if query and not upright_only else 1)
        frame_bytes = self.image_size ** 2 * 3
        samples = memoryview(decoded.pixels)
        inference_s = 0.0
        for start_index in range(0, len(decoded.timestamps), self.batch_size):
            chunk = decoded.timestamps[start_index:start_index + self.batch_size]
            block = bytearray(samples[start_index * frame_bytes:(start_index + len(chunk)) * frame_bytes])
            pixels = self.torch.frombuffer(block, dtype=self.torch.uint8).reshape(
                -1, self.image_size, self.image_size, 3,
            ).permute(0, 3, 1, 2)
            start = perf_counter()
            for angle in rotations:
                views = pixels.rot90(angle, (-2, -1)) if angle else pixels
                yield from zip(chunk, self._infer(views))
            inference_s += perf_counter() - start
        logging.getLogger("uvicorn.error").info(
            "%s %s job=%s device=%s embeddings=%d inference_s=%.3f", self.label,
            "query" if query else "reference", job.name, self.device, len(decoded.timestamps) * len(rotations), inference_s,
        )

    def _extract_samples(self, ffmpeg: FFmpegService, source: Path, output_dir: Path, fps: float,
                         frame_count: int, sample_size: int) -> tuple[list[Path], bytes | None]:
        if not self.crop_and_fit and (self.image_size, self.frame_stride) == (320, 1):
            paths = ffmpeg.extract_frames(source, output_dir, fps=fps, prefix="sscd")
            if len(paths) < frame_count:
                raise CommandError(f"{self.label}: 帧图与时间轴不匹配")
            return paths, None

        raw = ffmpeg.extract_rgb_samples(
            source, fps=fps, stride=self.frame_stride, size=sample_size, preserve_aspect=self.crop_and_fit,
        )
        expected_bytes = len(range(0, frame_count, self.frame_stride)) * sample_size ** 2 * 3
        if len(raw) < expected_bytes:
            raise CommandError(f"{self.label}: RGB 采样与时间轴不匹配")
        return [], raw

    def _infer(self, images):
        with self.inference_lock, self.torch.inference_mode():
            pixels = images.to(device=self.device, dtype=self.torch.float32).div_(255)
            vectors = self.model((pixels - self.mean) / self.std).cpu()
            if vectors.ndim != 2 or vectors.shape != (len(images), self.dimensions):
                raise ValueError(f"{self.label}: 模型输出应为 {self.dimensions} 维向量")
            if vectors.dtype != self.torch.float32:
                raise ValueError(f"{self.label}: 模型输出应为 FP32")
            if not self.torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
                raise ValueError(f"{self.label}: 模型输出了无效向量")
            return vectors.tolist()


class ISC21Encoder(SSCDEncoder):
    label = "ISC21"
    query_rotations = 1

    def __init__(self, model_path: Path):
        self.device = os.getenv("ISC21_DEVICE", os.getenv("SSCD_DEVICE", "cpu"))
        batch_size = os.getenv("ISC21_BATCH_SIZE", "4")
        if batch_size not in {"4", "8", "16"}:
            raise ValueError("ISC21_BATCH_SIZE 必须为 4、8 或 16")
        self.batch_size = int(batch_size)
        self.image_size = 512
        self.dimensions = 256
        self.frame_stride = int(os.getenv("SSCD_FRAME_STRIDE", "1"))
        if not 1 <= self.frame_stride <= 4:
            raise ValueError("SSCD_FRAME_STRIDE 应在 1～4")
        self.crop_and_fit = False
        self.version = f"{sha256_file(model_path)[:16]}_rgb512_s{self.frame_stride}"
        self._load_model(model_path, [0.5] * 3, [0.5] * 3)
