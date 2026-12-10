from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

from .config import AnalysisConfig
from .errors import VideoDataError
from .utils import ensure_tool, run_command


def read_episode_streams(path: Path) -> list[tuple[str, str, str]]:
    csv.field_size_limit(16 * 1024 * 1024)
    streams = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            show = (row.get("短剧ID") or "").strip()
            try:
                episodes = json.loads(row["分集JSON"])
                count = int(row["集数"])
                numbers = [int(str(entry["sort"])) for entry in episodes]
                if not show.isascii() or not show.isdecimal() or len(show) > 50:
                    raise ValueError("来源短剧 ID 无效")
                if count < 1 or sorted(numbers) != list(range(1, count + 1)):
                    raise ValueError("分集序号与总集数不一致")
                for number, entry in zip(numbers, episodes):
                    url = entry["m3u8_url"]
                    parts = urlsplit(url)
                    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                            or not parts.path.lower().endswith(".m3u8") or any(char.isspace() for char in url)):
                        raise ValueError(f"第 {number} 集的 HTTPS M3U8 地址无效")
                    key = (show, str(number))
                    if key in streams:
                        raise ValueError(f"第 {number} 集重复")
                    streams[key] = url
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"短剧 {show or '未知'} 的分集清单无效：{exc}") from None
    if not streams:
        raise ValueError("CSV 没有可导入的分集地址")
    return [(show, episode, url) for (show, episode), url in streams.items()]


def hls_input_options() -> list[str]:
    return ["-protocol_whitelist", "https,http,tls,tcp,crypto", "-rw_timeout", "8000000"]


def remux_episode(url: str, output: Path, *, timeout_s: int | None = None) -> None:
    config = AnalysisConfig.from_env()
    try:
        run_command([
            ensure_tool(config.ffmpeg_command), "-hide_banner", "-loglevel", "error", "-nostdin",
            *hls_input_options(), "-i", url, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
            "-movflags", "+faststart", str(output),
        ], timeout_s=min(config.command_timeout_s, timeout_s) if timeout_s else config.command_timeout_s)
    except VideoDataError as exc:
        raise OSError("无法读取参考分集的 M3U8") from exc
