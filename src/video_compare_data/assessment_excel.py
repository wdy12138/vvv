from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from string import ascii_uppercase
from xml.etree.ElementTree import Element, SubElement, tostring
from zipfile import ZIP_DEFLATED, ZipFile

from .assessment_input import LEVEL_NAMES

TEMPLATE = Path(__file__).with_name("web") / "assessment-template.xlsx"


def answer_values(sample: dict) -> list:
    level = sample["level"]
    label = LEVEL_NAMES[level - 1] if level is not None else None
    use_duration = level in (4, 5)
    values = [sample["sample_number"], sample["filename"], None, None, None, label,
              None, None, None, None, None, sample.get("duration_s") if use_duration else None]
    hit = sample.get("hit")
    if hit:
        start, end = (round(hit["reference"][key], 3) for key in ("start_s", "end_s"))
        query_start, query_end = (round(hit["query"][key], 3) for key in ("start_s", "end_s"))
        values[2:5] = [hit.get("show_id"), hit.get("episode"), hit.get("relative_path")]
        values[6:11] = [f"{start:g}–{end:g}", start, end, query_start, query_end]
        if not use_duration:
            values[11] = round(query_end - query_start, 3)
    return values


def _worksheet(original: bytes, samples: list, active: bool) -> bytes:
    before, rest = original.split(b"<sheetData>", 1)
    data, after = rest.split(b"</sheetData>", 1)
    header = data.split(b"</row>", 1)[0] + b"</row>"
    rows = Element("sheetData")
    for number, sample in enumerate(samples, start=2):
        row = SubElement(rows, "row", {"r": str(number), "spans": "1:12"})
        for column, value in zip(ascii_uppercase, answer_values(sample)):
            cell = SubElement(row, "c", {"r": f"{column}{number}", "s": str(2 + number % 2)})
            if isinstance(value, (int, float)):
                SubElement(cell, "v").text = str(value)
            elif value is not None:
                cell.set("t", "inlineStr")
                SubElement(SubElement(cell, "is"), "t").text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(value))
    last_row = 1 + len(samples)
    before = before.replace(b' tabSelected="1"', b"")
    if active:
        before = before.replace(b"<sheetView ", b'<sheetView tabSelected="1" ', 1)
    before = before.replace(b"A1:L26", f"A1:L{last_row}".encode())
    after = after.replace(b"A1:L26", f"A1:L{last_row}".encode())
    data = tostring(rows, encoding="utf-8") if samples else b"<sheetData></sheetData>"
    return before + data.replace(b"<sheetData>", b"<sheetData>" + header, 1) + after


def _full_workbook_part(name: str, data: bytes) -> bytes:
    # Reuse the template's first sheet and remove all links to the other tabs.
    if name == "xl/workbook.xml":
        data = re.sub(rb'<sheet [^>]*sheetId="[2-5]"[^>]*/>', b"", data)
        data = re.sub(rb'<definedName [^>]*localSheetId="[1-4]"[^>]*>.*?</definedName>', b"", data)
        data = data.replace(LEVEL_NAMES[0].encode(), "全量考核".encode())
    elif name in {"xl/_rels/workbook.xml.rels", "[Content_Types].xml"}:
        data = re.sub(rb'<(?:Relationship|Override) [^>]*worksheets/sheet[2-5]\.xml"[^>]*/>', b"", data)
    elif name == "docProps/app.xml":
        data = data.replace(b"<vt:i4>5</vt:i4>", b"<vt:i4>1</vt:i4>")
        data = re.sub(rb'<TitlesOfParts>.*?</TitlesOfParts>',
                      '<TitlesOfParts><vt:vector size="1" baseType="lpstr"><vt:lpstr>全量考核</vt:lpstr>'
                      '</vt:vector></TitlesOfParts>'.encode(), data)
    return data


def build_answer_card(samples: list[dict], selected_level: int | None) -> bytes:
    # Existing graded batches still use the original five-sheet answer card.
    full = selected_level is None and all(sample["level"] is None for sample in samples)
    labels = ("全量考核",) if full else LEVEL_NAMES
    sheets = {f"xl/worksheets/sheet{level}.xml": samples if full else [s for s in samples if s["level"] == level]
              for level in range(1, len(labels) + 1)}
    active = 1 if full else selected_level or min((sample["level"] for sample in samples), default=1)
    target = BytesIO()
    with ZipFile(TEMPLATE) as source, ZipFile(target, "w", compression=ZIP_DEFLATED) as output:
        for name in source.namelist():
            if name.startswith("xl/worksheets/sheet") and name not in sheets:
                continue
            data = source.read(name)
            if full:
                data = _full_workbook_part(name, data)
            if name in sheets:
                data = _worksheet(data, sheets[name], name == f"xl/worksheets/sheet{active}.xml")
            if name == "xl/workbook.xml":
                data = data.replace(b"<workbookView ", f'<workbookView activeTab="{active - 1}" '.encode(), 1)
                for level, label in enumerate(labels, 1):
                    count = len(sheets[f"xl/worksheets/sheet{level}.xml"])
                    data = data.replace(f"{label}!$A$1:$L$26".encode(), f"{label}!$A$1:$L${count + 1}".encode())
            if name == "xl/sharedStrings.xml":
                data = re.sub(rb' count="\d+"', f' count="{12 * len(labels)}"'.encode(), data, count=1)
            output.writestr(name, data)
    return target.getvalue()
