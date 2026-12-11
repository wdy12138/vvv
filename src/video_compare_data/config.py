from __future__ import annotations

import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit


DEFAULT_BGM_MODEL_DIR = "data/models/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
MAX_VISION_OCR_PROCESSES = 8
DEFAULT_OCR_BACKEND = "vision" if sys.platform == "darwin" else "none"
OCR_RELEASED = False
ASR_RELEASED = False


def runtime_text_sources() -> frozenset[str]:
    sources = {"embedded_subtitle"}
    if OCR_RELEASED:
        sources.add("ocr")
    if ASR_RELEASED:
        sources.add("asr")
    return frozenset(sources)


CONFIG_FIELDS = {
    "mysql": {
        "host": "MYSQL_HOST", "port": "MYSQL_PORT", "database": "MYSQL_DATABASE",
        "user": "MYSQL_USER", "password": "MYSQL_PASSWORD",
    },
    "milvus": {
        "uri": "MILVUS_URI", "database": "MILVUS_DB", "token": "MILVUS_TOKEN",
        "collection_prefix": "MILVUS_COLLECTION_PREFIX",
    },
    "text_search": {"lexical_mode": "TEXT_LEXICAL_MODE"},
    "ocr": {
        "backend": "OCR_BACKEND", "base_url": "BAILIAN_OCR_BASE_URL",
        "model": "BAILIAN_OCR_MODEL", "api_key": "DASHSCOPE_API_KEY",
        "region": "OCR_REGION", "scan_interval_s": "OCR_SCAN_INTERVAL_S",
        "light_text": "OCR_LIGHT_TEXT", "vision_workers": "OCR_VISION_WORKERS",
    },
    "asr": {
        "separate_bgm": "ASR_SEPARATE_BGM", "separation_model": "ASR_SEPARATION_MODEL",
        "auto_bgm": "ASR_AUTO_BGM", "bgm_model_dir": "ASR_BGM_MODEL_DIR",
    },
}


def parse_ocr_region(value: str) -> tuple[float, float, float, float]:
    try:
        x, y, width, height = (float(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise ValueError("OCR 区域应为 x,y,width,height 四个比例值") from exc
    if not (0 <= x < 1 and 0 <= y < 1 and 0.05 <= width <= 1 - x and 0.05 <= height <= 1 - y):
        raise ValueError("OCR 区域必须在画面内，宽高至少为画面的 5%")
    return x, y, width, height


def _mysql_dsn_settings(value):
    match = re.fullmatch(r"([^:]+):(.*)@tcp\(([^()]+)\)/([^?/#]+)(?:\?(.*))?", value) if isinstance(value, str) else None
    if match is None:
        raise ValueError("mysql.dsn 应使用 user:password@tcp(host:port)/database 格式")
    user, password, address, database, query = match.groups()
    try:
        endpoint = urlsplit("//" + address)
        host, port = endpoint.hostname, endpoint.port
        if not host or endpoint.netloc != address or endpoint.username is not None or port == 0:
            raise ValueError()
    except ValueError:
        raise ValueError("mysql.dsn 的 TCP 地址无效") from None
    options = parse_qs(query or "", keep_blank_values=True)
    if options.keys() - {"charset"} or options.get("charset", ["utf8mb4"]) not in (
        ["utf8mb4"], ["utf8"], ["utf8mb3"], ["utf8mb4,utf8"],
    ):
        raise ValueError("mysql.dsn 目前只接受 utf8mb4 或兼容的 UTF-8 charset 选项")
    # Keep the PyMySQL connection on utf8mb4, including with legacy charset=utf8 DSNs.
    return {"MYSQL_USER": user, "MYSQL_PASSWORD": password, "MYSQL_HOST": host,
            "MYSQL_PORT": str(port or 3306), "MYSQL_DATABASE": database}


def load_config():
    configured = os.getenv("VIDEO_DATA_CONFIG")
    path = Path(configured).expanduser() if configured else Path("config.yaml")
    if not configured and not path.is_file():
        return
    import yaml

    try:
        settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f"（第 {mark.line + 1} 行）" if mark else ""
        raise ValueError(f"配置文件格式错误 {path}{location}") from None
    if settings is None:
        return
    if not isinstance(settings, dict) or settings.keys() - CONFIG_FIELDS.keys():
        raise ValueError(f"配置文件包含不支持的配置分组 {path}")
    values = {}
    for section, fields in CONFIG_FIELDS.items():
        options = settings.get(section)
        if options is None:
            continue
        extra_fields = {"mysql": {"dsn"}, "milvus": {"user", "password"}}
        supported = fields.keys() | extra_fields.get(section, set())
        if not isinstance(options, dict) or options.keys() - supported:
            raise ValueError(f"{section} 配置项无效")
        if section == "mysql" and options.get("dsn") is not None:
            values.update(_mysql_dsn_settings(options["dsn"]))
        if section == "milvus" and any(options.get(key) is not None for key in ("user", "password")):
            user, password = options.get("user"), options.get("password")
            if not isinstance(user, str) or not user or not isinstance(password, str) or not password:
                raise ValueError("milvus.user 与 milvus.password 必须同时填写")
            values["MILVUS_TOKEN"] = f"{user}:{password}"
        for key, value in options.items():
            if value is None or key not in fields:
                continue
            if key == "port":
                if type(value) is not int or not 1 <= value <= 65535:
                    raise ValueError("mysql.port 必须是 1–65535 之间的整数")
            elif not isinstance(value, str):
                if (section, key) in {("asr", "separate_bgm"), ("asr", "auto_bgm"), ("ocr", "light_text")} and type(value) is bool:
                    value = str(value).lower()
                elif (section, key) == ("ocr", "scan_interval_s") and type(value) in (int, float):
                    value = str(value)
                elif (section, key) == ("ocr", "vision_workers") and type(value) is int:
                    value = str(value)
                else:
                    raise ValueError(f"{section}.{key} 配置类型无效")
            if section == "milvus" and key == "uri":
                value = value.strip()
                if value and "://" not in value:
                    value = "http://" + value
            values[fields[key]] = str(value)
    os.environ.update(values)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def sscd_dimensions() -> int:
    dimensions = int(os.getenv("SSCD_DIMENSIONS", "512"))
    if dimensions not in {512, 1024}:
        raise ValueError("SSCD_DIMENSIONS 必须为 512 或 1024")
    return dimensions


@dataclass(slots=True)
class AnalysisConfig:
    visual_fps: float = 1.0
    ocr_interval_s: float = 3.0
    text_window_s: float = 30.0
    text_stride_s: float = 17.0
    image_width: int = 640
    jpeg_quality: int = 3
    asr_backend: str = "none"
    asr_policy: str = "never"
    asr_model: str = "base"
    asr_language: str = "zh"
    whisper_command: str = "whisper"
    ocr_backend: str = "none"
    ocr_languages: str = "zh-Hans+en-US"
    ocr_min_confidence: float = 35.0
    ocr_crop_min_confidence: float = 30.0
    ocr_vision_workers: int = MAX_VISION_OCR_PROCESSES
    ffmpeg_command: str = "ffmpeg"
    ffprobe_command: str = "ffprobe"
    command_timeout_s: int = 7200
    keep_frames: bool = True
    extract_embedded_subtitles: bool = True
    extract_audio_track: bool = True
    whisper_cpp_command: str = "whisper-cli"
    whisper_cpp_model: str | None = None
    bailian_ocr_base_url: str | None = None
    bailian_ocr_model: str = "qwen3.5-ocr"
    ocr_region: str | None = None
    ocr_scan_interval_s: float = 0.5
    ocr_light_text: bool = False
    asr_separate_bgm: bool = False
    asr_separation_model: str = "data/models/UVR-MDX-NET-Inst_HQ_4.onnx"
    asr_auto_bgm: bool = False
    asr_bgm_model_dir: str = DEFAULT_BGM_MODEL_DIR

    def __post_init__(self) -> None:
        if self.ocr_backend == "tesseract":
            self.ocr_backend = DEFAULT_OCR_BACKEND

    @property
    def asr_command(self) -> str:
        if self.asr_backend == "whisper.cpp":
            return self.whisper_cpp_command
        return self.whisper_command

    @classmethod
    def from_env(cls) -> "AnalysisConfig":
        return cls(
            visual_fps=float(os.getenv("VISUAL_FPS", "1")),
            text_window_s=float(os.getenv("TEXT_WINDOW_S", "30")),
            text_stride_s=float(os.getenv("TEXT_STRIDE_S", "17")),
            image_width=int(os.getenv("FRAME_WIDTH", "640")),
            jpeg_quality=int(os.getenv("JPEG_QUALITY", "3")),
            ffmpeg_command=os.getenv("FFMPEG_COMMAND", "ffmpeg"),
            ffprobe_command=os.getenv("FFPROBE_COMMAND", "ffprobe"),
            command_timeout_s=int(os.getenv("COMMAND_TIMEOUT_S", "7200")),
            keep_frames=_env_bool("KEEP_FRAMES", True),
            extract_embedded_subtitles=_env_bool("EXTRACT_EMBEDDED_SUBTITLES", True),
            **(dict(
                asr_backend=os.getenv("ASR_BACKEND", "none"),
                asr_policy=os.getenv("ASR_POLICY", "if_no_subtitle"),
                asr_separate_bgm=_env_bool("ASR_SEPARATE_BGM", False),
                asr_separation_model=os.getenv("ASR_SEPARATION_MODEL", "data/models/UVR-MDX-NET-Inst_HQ_4.onnx"),
                asr_auto_bgm=_env_bool("ASR_AUTO_BGM", False),
                asr_bgm_model_dir=os.getenv("ASR_BGM_MODEL_DIR", DEFAULT_BGM_MODEL_DIR),
                asr_model=os.getenv("ASR_MODEL", "base"),
                asr_language=os.getenv("ASR_LANGUAGE", "zh"),
                whisper_command=os.getenv("WHISPER_COMMAND", "whisper"),
                whisper_cpp_command=os.getenv("WHISPER_CPP_COMMAND", "whisper-cli"),
                whisper_cpp_model=os.getenv("WHISPER_CPP_MODEL") or None,
            ) if ASR_RELEASED else {}),
            **(dict(
                ocr_backend=os.getenv("OCR_BACKEND", "none"),
                ocr_interval_s=float(os.getenv("OCR_INTERVAL_S", "3")),
                ocr_region=os.getenv("OCR_REGION") or None,
                ocr_scan_interval_s=float(os.getenv("OCR_SCAN_INTERVAL_S", "0.5")),
                ocr_light_text=_env_bool("OCR_LIGHT_TEXT", False),
                bailian_ocr_base_url=os.getenv("BAILIAN_OCR_BASE_URL") or None,
                bailian_ocr_model=os.getenv("BAILIAN_OCR_MODEL", "qwen3.5-ocr"),
                ocr_languages=os.getenv("OCR_LANGUAGES", "zh-Hans+en-US"),
                ocr_min_confidence=float(os.getenv("OCR_MIN_CONFIDENCE", "35")),
                ocr_crop_min_confidence=float(os.getenv("OCR_CROP_MIN_CONFIDENCE", "30")),
                ocr_vision_workers=int(os.getenv("OCR_VISION_WORKERS", str(MAX_VISION_OCR_PROCESSES))),
            ) if OCR_RELEASED else {}),
        )

    @classmethod
    def visual_only_from_env(cls) -> "AnalysisConfig":
        config = cls.from_env()
        config.ocr_backend = config.asr_backend = "none"
        config.ocr_region = None
        config.asr_policy = "never"
        config.asr_auto_bgm = config.asr_separate_bgm = False
        config.extract_audio_track = config.extract_embedded_subtitles = False
        return config

    def validate(self) -> None:
        if self.visual_fps <= 0:
            raise ValueError("visual_fps must be positive")
        if self.ocr_interval_s <= 0:
            raise ValueError("ocr_interval_s must be positive")
        if not 0.1 <= self.ocr_scan_interval_s <= 3:
            raise ValueError("ocr_scan_interval_s must be between 0.1 and 3 seconds")
        if self.ocr_region and self.ocr_region != "auto":
            parse_ocr_region(self.ocr_region)
        if self.text_window_s <= 0 or self.text_stride_s <= 0:
            raise ValueError("text window and stride must be positive")
        if self.asr_policy not in {"always", "if_no_subtitle", "never"}:
            raise ValueError("asr_policy must be always, if_no_subtitle, or never")
        if self.asr_backend not in {"whisper", "whisper.cpp", "none"}:
            raise ValueError("asr_backend must be whisper, whisper.cpp, or none")
        if self.ocr_backend not in {"vision", "bailian", "none"}:
            raise ValueError("ocr_backend must be vision, bailian, or none")
        if not 1 <= self.ocr_vision_workers <= MAX_VISION_OCR_PROCESSES:
            raise ValueError(f"ocr_vision_workers must be between 1 and {MAX_VISION_OCR_PROCESSES}")
        if not (0 <= self.ocr_min_confidence <= 100 and 0 <= self.ocr_crop_min_confidence <= 100):
            raise ValueError("OCR confidence thresholds must be between 0 and 100")

    def to_dict(self) -> dict:
        values = asdict(self)
        values.pop("bailian_ocr_base_url")
        return values


@dataclass(slots=True)
class ServiceConfig:
    jobs_dir: Path = Path("data/jobs")
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024
    jobs_scratch_dir: Path | None = None

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        scratch_dir = os.getenv("JOBS_SCRATCH_DIR")
        return cls(
            jobs_dir=Path(os.getenv("JOBS_DIR", "data/jobs")),
            max_upload_bytes=int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024 * 1024 * 1024))),
            jobs_scratch_dir=Path(scratch_dir) if scratch_dir else None,
        )
