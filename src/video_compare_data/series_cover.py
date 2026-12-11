from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

MAX_COVER_BYTES = 5 * 1024 * 1024
FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}


@dataclass(frozen=True)
class SeriesCover:
    filename: str
    source: str


def cover_image_suffix(data: bytes) -> str | None:
    from PIL import Image

    if not 0 < len(data) <= MAX_COVER_BYTES:
        return None
    try:
        with Image.open(BytesIO(data)) as image:
            suffix = FORMATS.get(image.format)
            image.verify()
            return suffix
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None


def _download_cover(raw: str) -> bytes:
    url = raw.strip()
    if url.startswith('"'):
        url = json.loads(url)
    if not isinstance(url, str) or urlsplit(url).scheme != "https":
        return b""
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=7) as response:
        return response.read(MAX_COVER_BYTES + 1)


def _store(output: Path, data: bytes, suffix: str) -> SeriesCover:
    filename = f"series-cover.{suffix}"
    with tempfile.NamedTemporaryFile(prefix=".series-cover-", dir=output, delete=False) as temporary:
        path = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            path.replace(output / filename)
        finally:
            path.unlink(missing_ok=True)
    return SeriesCover(filename, "metadata")


def ensure_series_cover(output: Path, urls: tuple[str, ...]) -> SeriesCover | None:
    for suffix in FORMATS.values():
        path = output / f"series-cover.{suffix}"
        if path.is_file() and path.stat().st_size <= MAX_COVER_BYTES and cover_image_suffix(path.read_bytes()) == suffix:
            return SeriesCover(path.name, "existing_file")
    for raw in urls:
        try:
            data = _download_cover(raw)
        except (OSError, ValueError):
            continue
        if suffix := cover_image_suffix(data):
            output.mkdir(parents=True, exist_ok=True)
            return _store(output, data, suffix)
    return None
