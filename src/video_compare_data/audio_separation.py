from __future__ import annotations

import tempfile
import wave
from functools import lru_cache
from pathlib import Path
from threading import Lock

from .ffmpeg_service import FFmpegService


_separation_lock = Lock()
_SAMPLE_RATE = 44100


@lru_cache(maxsize=1)
def _load_separator(model: Path, version: int):
    import sherpa_onnx

    return sherpa_onnx.OfflineSourceSeparation(
        sherpa_onnx.OfflineSourceSeparationConfig(
            model=sherpa_onnx.OfflineSourceSeparationModelConfig(
                uvr=sherpa_onnx.OfflineSourceSeparationUvrModelConfig(model=str(model)),
                num_threads=4, provider="cpu",
            )
        )
    )


def separate_dialogue(
    ffmpeg: FFmpegService, source: Path, original_audio: Path, output_path: Path, model_path: Path
) -> Path:
    import numpy as np

    if model_path.name.casefold() != "uvr-mdx-net-inst_hq_4.onnx":
        raise ValueError("BGM separation expects the UVR-MDX-NET-Inst_HQ_4 model")
    model = model_path.resolve()
    version = model.stat().st_mtime_ns
    with tempfile.TemporaryDirectory(prefix="video-dialogue-") as scratch:
        root = Path(scratch)
        source_audio = ffmpeg.extract_audio(source, root / "stereo.wav", sample_rate=_SAMPLE_RATE, channels=2)
        if source_audio is None:
            raise ValueError("could not extract time-aligned stereo audio")
        with wave.open(str(source_audio), "rb") as wav:
            samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
            samples = np.ascontiguousarray(samples.reshape(-1, 2).T, dtype=np.float32) / 32768
        with _separation_lock:
            separated = _load_separator(model, version).process(sample_rate=_SAMPLE_RATE, samples=samples)
        # This model predicts accompaniment. Sherpa stores the wave residual at index 1.
        residual = np.asarray(separated.stems[1].data, dtype=np.float32)
        if (separated.sample_rate != _SAMPLE_RATE or residual.shape != samples.shape
                or not np.isfinite(residual).all() or not np.any(residual)):
            raise ValueError("BGM separator produced invalid or misaligned audio")

        stereo_output = root / "dialogue.wav"
        with wave.open(str(stereo_output), "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(2)
            wav.setframerate(_SAMPLE_RATE)
            wav.writeframes(np.clip(residual.T * 32768, -32768, 32767).astype("<i2").tobytes())
        mono = ffmpeg.extract_audio(stereo_output, root / "dialogue_16k.wav")
        if mono is None:
            raise ValueError("could not convert separated dialogue to ASR audio")
        with wave.open(str(original_audio)) as original, wave.open(str(mono)) as cleaned:
            if abs(original.getnframes() - cleaned.getnframes()) > 320:
                raise ValueError("separated dialogue duration differs from the source timeline")
        # The temporary directory may be on a different filesystem than the job.
        output_path.write_bytes(mono.read_bytes())
    return output_path
