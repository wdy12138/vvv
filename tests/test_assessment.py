import json
from collections import Counter
from io import BytesIO
from threading import Barrier, Lock
from time import sleep
from xml.etree import ElementTree
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient

from video_compare_data.assessment import register_assessment
from video_compare_data.assessment_input import classify_samples, read_manifest
from video_compare_data.utils import atomic_write_json


def test_flat_directory_uses_explicit_level_instead_of_file_order():
    names = [f"root/T{level}_{i:03d}.mp4" for i in range(50, 0, -1) for level in range(5, 0, -1)]
    samples = classify_samples(names, None, ({}, {}))
    assert Counter(sample.level for sample in samples) == {level: 50 for level in range(1, 6)}
    assert samples[0].filename == "T1_001.mp4"
    assert samples[-1].filename == "T5_050.mp4"

    renamed = [f"S{number:03d}.mp4" for number in range(250)]
    rows = [{"文件": name, "级别": 1 + index % 5} for index, name in enumerate(renamed)]
    manifest = read_manifest(BytesIO(json.dumps({"样本": rows}).encode()))
    assert len(classify_samples(list(reversed(renamed)), None, manifest)) == 250


def test_assessment_upload_schedule_and_answer_card(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    ledger = tmp_path / "references.jsonl"
    ledger.write_text('{"job_id":"one","source_id":"7712508747834199065","member":"原片/001.mp4"}\n')
    monkeypatch.setenv("ASSESSMENT_REFERENCE_MAP", str(ledger))
    monkeypatch.delenv("ASSESSMENT_LEVEL4_WORKERS", raising=False)
    lock = Lock()
    first_grade_four_group = Barrier(4, timeout=5)
    started = Counter()
    in_progress = Counter()
    peaks = Counter()
    events = []

    def run_job(source, job_id):
        level = int(source.read_bytes())
        with lock:
            assert not any(count for grade, count in in_progress.items() if grade != level)
            in_progress[level] += 1
            peaks[level] = max(peaks[level], in_progress[level])
            started[level] += 1
            wait_for_group = level == 4 and started[level] <= 4
            events.append(level)
        if wait_for_group:
            first_grade_four_group.wait()
        sleep(0.004)
        atomic_write_json(source.parent.parent / "output" / "manifest.json", {"media": {"duration_s": 10}})
        atomic_write_json(jobs / job_id / "status.json", {"status": "completed"})
        with lock:
            in_progress[level] -= 1

    def hit(id, score):
        return {"reference_video": {"id": id, "title": id, "episode": "1"}, "score": score,
                "query": {"start_s": 1, "end_s": 2.5}, "reference": {"start_s": 2, "end_s": 3.5}}

    app = FastAPI()
    register_assessment(app, web_dir=tmp_path, jobs_dir=jobs, max_video_bytes=10_000,
                        safe_filename=str, run_job=run_job, reference_metadata=lambda _: None,
                        read_report=lambda _: {"hits": [hit("one", 50), hit("two", 70)]})

    zipped = BytesIO()
    grades = {1: "一级", 2: "2级", 3: "三级", 4: "4级", 5: "T5"}
    with ZipFile(zipped, "w") as archive:
        for level in reversed(grades):
            for number in range(50):
                archive.writestr(f"输入/{grades[level]}/S{number:03d}.mp4", str(level))
        archive.writestr("__MACOSX/._S001.mp4", "ignored")
    with TestClient(app) as client:
        assert client.get("/v1/assessments/config").json()["workers"] == {"1": 8, "2": 8, "3": 8, "4": 4, "5": 1}
        response = client.post("/v1/assessments", data={"mode": "full"},
                               files={"files": ("all.zip", zipped.getvalue())})
        assert response.status_code == 202, response.text
        url = "/v1/assessments/" + response.json()["id"]
        full = client.get(url).json()
        assert full["status"] == "completed"
        assert len(full["samples"]) == 250
        assert {sample["hit"]["id"] for sample in full["samples"]} == {"one"}
        assert events == sorted(events)
        assert all(1 < peaks[level] <= 8 for level in (1, 2, 3))
        assert peaks[4] == 4 and peaks[5] == 1
        card = client.get(url + "/answer-card")
        assert card.status_code == 200
        namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        with ZipFile(BytesIO(card.content)) as workbook:
            for level in grades:
                sheet = ElementTree.fromstring(workbook.read(f"xl/worksheets/sheet{level}.xml"))
                rows = sheet.findall(f"{namespace}sheetData/{namespace}row")
                assert len(rows) == 51
                cells = {cell.get("r"): "".join(cell.itertext()) for cell in rows[1]}
                assert cells["C2"] == "7712508747834199065"
                assert cells["E2"] == "原片/001.mp4"
                assert cells["L2"] == ("10" if level >= 4 else "1.5")
        files = [("files", (f"S{i:03d}.mp4", b"5")) for i in range(50)]
        response = client.post("/v1/assessments", data={"mode": "single", "level": "五级"}, files=files)
        assert response.status_code == 202, response.text
        single = client.get("/v1/assessments/" + response.json()["id"]).json()
        assert single["status"] == "completed"
        assert len(single["samples"]) == 50
        assert all(sample["level"] == 5 for sample in single["samples"])
        assert client.post("/v1/assessments", data={"mode": "single", "level": "5"}, files=files[:-1]).status_code == 422
