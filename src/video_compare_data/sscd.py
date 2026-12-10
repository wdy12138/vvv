from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from threading import Lock
from time import perf_counter

from .config import AnalysisConfig
from .ffmpeg_service import FFmpegService
from .utils import sha256_file


logger = logging.getLogger(__name__)


class SSCDEncoder:
    dimensions = 512

    def __init__(self, model_path: Path):
        from PIL import Image
        import torch

        self.torch = torch
        self.image = Image
        self.device = os.getenv("SSCD_DEVICE", "cpu")
        self.image_size = int(os.getenv("SSCD_IMAGE_SIZE", "320"))
        self.frame_stride = int(os.getenv("SSCD_FRAME_STRIDE", "1"))
        if not 128 <= self.image_size <= 512 or not 1 <= self.frame_stride <= 4:
            raise ValueError("SSCD_IMAGE_SIZE 应在 128～512，SSCD_FRAME_STRIDE 应在 1～4")
        if self.device not in {"cpu", "mps"}:
            raise ValueError("SSCD_DEVICE 必须为 cpu 或 mps")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("SSCD_DEVICE=mps，但 PyTorch 无法使用 MPS")
        self.version = sha256_file(model_path)[:16]
        if (self.image_size, self.frame_stride) != (320, 1):
            self.version += f"_rgb{self.image_size}_s{self.frame_stride}"
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.inference_lock = Lock()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).reshape(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).reshape(1, 3, 1, 1)

    def encode(self, job: Path, filename: str, frames: list[dict], fps: float, *, query: bool = False,
               resolve_source=None):
        if not frames:
            return
        selected = frames[::self.frame_stride]
        with tempfile.TemporaryDirectory(prefix="video-sscd-") as scratch:
            workspace = Path(scratch)
            paths = sorted((job / "output" / "frames" / "visual").glob("visual_*.jpg"))
            raw = None
            if len(paths) < len(frames):
                source = job / "input" / Path(filename).name
                if not source.is_file() and resolve_source is not None:
                    source = resolve_source(job, workspace / "source") or source
                if not query and not source.is_file():
                    logger.warning("分集 %s 缺少原片或帧图，向量索引仅保留 dHash", job.name)
                    return
                if (self.image_size, self.frame_stride) == (320, 1):
                    paths = FFmpegService(AnalysisConfig.from_env()).extract_frames(source, workspace, fps=fps, prefix="sscd")
                else:
                    raw = FFmpegService(AnalysisConfig.from_env()).extract_rgb_samples(
                        source, fps=fps, stride=self.frame_stride, size=self.image_size,
                    )
            rotations = range(4) if query else range(1)
            inference_s = 0.0
            for start_index in range(0, len(selected), 16):
                chunk = selected[start_index:start_index + 16]
                if raw is None:
                    if len(paths) < len(frames):
                        raise ValueError("SSCD: 帧图与时间轴不匹配")
                    block = bytearray()
                    for path in paths[start_index*self.frame_stride:(start_index+len(chunk))*self.frame_stride:self.frame_stride]:
                        with self.image.open(path) as image:
                            block.extend(image.convert("RGB").resize((self.image_size, self.image_size), self.image.Resampling.BILINEAR).tobytes())
                else:
                    frame_bytes = self.image_size ** 2 * 3
                    block = bytearray(memoryview(raw)[start_index*frame_bytes:(start_index+len(chunk))*frame_bytes])
                    if len(block) != len(chunk)*frame_bytes:
                        raise ValueError("SSCD: RGB 采样与时间轴不匹配")
                pixels = self.torch.frombuffer(block, dtype=self.torch.uint8).reshape(-1, self.image_size, self.image_size, 3).permute(0, 3, 1, 2)
                start = perf_counter()
                for angle in rotations:
                    views = pixels.rot90(angle, (-2, -1)) if angle else pixels
                    vectors = self._infer(views)
                    yield from zip((frame["timestamp_s"] for frame in chunk), vectors)
                inference_s += perf_counter()-start
            logging.getLogger("uvicorn.error").info(
                "SSCD %s job=%s device=%s embeddings=%d inference_s=%.3f",
                "query" if query else "reference", job.name, self.device, len(selected) * len(rotations), inference_s,
            )

    def _infer(self, images):
        with self.inference_lock, self.torch.inference_mode():
            pixels = images.to(device=self.device, dtype=self.torch.float32).div_(255)
            vectors = self.model((pixels - self.mean) / self.std).cpu()
            if vectors.ndim != 2 or vectors.shape != (len(images), self.dimensions):
                raise ValueError("SSCD: 模型输出应为 512 维向量")
            if vectors.dtype != self.torch.float32:
                raise ValueError("SSCD: 模型输出应为 FP32")
            if not self.torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
                raise ValueError("SSCD: 模型输出了无效向量")
            return vectors.tolist()
