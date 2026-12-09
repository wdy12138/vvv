from __future__ import annotations

import wave
from functools import lru_cache
from pathlib import Path


_SAMPLE_RATE = 16000
_WINDOW_SECONDS = 4
_MAX_WINDOWS = 24
_MUSIC_EVENTS = {"Music", "Background music"}
_SPEECH_EVENTS = {"Speech", "Conversation", "Narration, monologue", "Speech synthesizer"}
_MUSIC_THRESHOLD = .50
_SPEECH_THRESHOLD = .25


@lru_cache(maxsize=1)
def _load_tagger(model: Path, labels: Path):
    import sherpa_onnx

    # The native constructor expects both files to exist.
    for path in (model, labels):
        if not path.is_file():
            raise FileNotFoundError(f"缺少 BGM 判定文件 {path}")
    return sherpa_onnx.AudioTagging(
        sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(
                zipformer=sherpa_onnx.OfflineZipformerAudioTaggingModelConfig(model=str(model)),
                num_threads=1,
                provider="cpu",
            ),
            labels=str(labels),
            top_k=527,
        )
    )


def detect_bgm(audio: Path, model_dir: Path) -> dict:
    import numpy as np

    model_dir = model_dir.resolve()
    tagger = _load_tagger(model_dir / "model.int8.onnx", model_dir / "class_labels_indices.csv")
    width = _WINDOW_SECONDS * _SAMPLE_RATE
    tested = 0
    overlap = 0
    with wave.open(str(audio), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, _SAMPLE_RATE):
            raise ValueError("BGM 判定需要 16 kHz 单声道 PCM 音频")
        frames = wav.getnframes()
        windows = min(_MAX_WINDOWS, max(1, (frames + width - 1) // width))
        required = min(2, windows)
        for index in range(windows):
            start = round(index * max(0, frames - width) / max(1, windows - 1))
            wav.setpos(start)
            samples = np.frombuffer(wav.readframes(width), dtype="<i2")
            tested += 1
            if not samples.any():
                continue
            normalized = samples.astype(np.float32) / 32768
            if len(normalized) < width:
                normalized = np.pad(normalized, (0, width - len(normalized)))
            stream = tagger.create_stream()
            stream.accept_waveform(_SAMPLE_RATE, normalized)
            scores = {event.name: event.prob for event in tagger.compute(stream)}
            music = max(scores.get(name, 0.) for name in _MUSIC_EVENTS)
            speech = max(scores.get(name, 0.) for name in _SPEECH_EVENTS)
            if music >= _MUSIC_THRESHOLD and speech >= _SPEECH_THRESHOLD:
                overlap += 1
                if overlap >= required:
                    break
    return {"status": "overlap" if overlap >= required else "no_overlap",
            "windows_tested": tested, "overlap_windows": overlap}
