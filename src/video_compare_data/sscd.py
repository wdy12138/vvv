from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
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
        if self.device not in {"cpu", "mps"}:
            raise ValueError("SSCD_DEVICE 必须为 cpu 或 mps")
        if self.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("SSCD_DEVICE=mps，但 PyTorch 无法使用 MPS")
        self.version = sha256_file(model_path)[:16]
        self.model = torch.jit.load(str(model_path), map_location=self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)

    def encode(self, job: Path, filename: str, frames: list[dict], fps: float, *, query: bool = False,
               resolve_source=None):
        if not frames:
            return
        with tempfile.TemporaryDirectory(prefix="video-sscd-") as scratch:
            workspace = Path(scratch)
            paths = sorted((job / "output" / "frames" / "visual").glob("visual_*.jpg"))
            if len(paths) < len(frames):
                source = job / "input" / Path(filename).name
                if not source.is_file() and resolve_source is not None:
                    source = resolve_source(job, workspace / "source") or source
                if not query and not source.is_file():
                    logger.warning("分集 %s 缺少原片或帧图，向量索引仅保留 dHash", job.name)
                    return
                paths = FFmpegService(AnalysisConfig.from_env()).extract_frames(
                    source, workspace, fps=fps, prefix="sscd",
                )
            if len(paths) < len(frames):
                raise ValueError("SSCD: 帧图与时间轴不匹配")
            angles = (None, self.image.Transpose.ROTATE_90, self.image.Transpose.ROTATE_180,
                      self.image.Transpose.ROTATE_270) if query else (None,)
            batch, timestamps = [], []
            inference_s = 0.0

            def encode_batch():
                nonlocal inference_s
                start = perf_counter()
                vectors = self._infer(batch)
                inference_s += perf_counter() - start
                return zip(timestamps, vectors)

            for frame, path in zip(frames, paths):
                with self.image.open(path) as file:
                    image = file.convert("RGB").resize((320, 320), self.image.Resampling.BILINEAR)
                for angle in angles:
                    view = image if angle is None else image.transpose(angle)
                    pixels = self.torch.frombuffer(bytearray(view.tobytes()), dtype=self.torch.uint8)
                    pixels = pixels.reshape(320, 320, 3).permute(2, 0, 1).float().div_(255)
                    batch.append((pixels - self.mean) / self.std)
                    timestamps.append(frame["timestamp_s"])
                if len(batch) >= 16:
                    yield from encode_batch()
                    batch, timestamps = [], []
            if batch:
                yield from encode_batch()
            logging.getLogger("uvicorn.error").info(
                "SSCD %s job=%s device=%s embeddings=%d inference_s=%.3f",
                "query" if query else "reference", job.name, self.device, len(frames) * len(angles), inference_s,
            )

    def _infer(self, images):
        with self.torch.inference_mode():
            vectors = self.model(self.torch.stack(images).to(self.device)).cpu()
            if vectors.ndim != 2 or vectors.shape != (len(images), self.dimensions):
                raise ValueError("SSCD: 模型输出应为 512 维向量")
            if vectors.dtype != self.torch.float32:
                raise ValueError("SSCD: 模型输出应为 FP32")
            if not self.torch.isfinite(vectors).all() or (vectors.norm(dim=1) == 0).any():
                raise ValueError("SSCD: 模型输出了无效向量")
            return vectors.tolist()
