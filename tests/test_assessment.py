import json
from io import BytesIO
from threading import Barrier, Lock
from time import sleep
from xml.etree import ElementTree
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient

from video_compare_data.assessment import register_assessment
from video_compare_data.assessment_excel import build_answer_card
from video_compare_data.assessment_input import classify_samples, read_manifest
from video_compare_data.utils import atomic_write_json


def test_full_upload_preserves_order_and_ignores_level_hints():
    names = ["L5_001.mp4", "随机视频.mp4", "三级/T1_004.mp4", "2级/sample.mp4", "一级/sample.mp4"]
    rows = [{"文件": name, "级别": 4} for name in names]
    manifest = read_manifest(BytesIO(json.dumps({"样本": rows}).encode()))
    samples = classify_samples(names, None, manifest)
    assert [s.relative_path for s in samples] == names
    assert all(s.level is None for s in samples)
    assert [s.sample_number for s in samples] == ["L5_001", "随机视频", "T1_004", "2级/sample", "一级/sample"]


def test_legacy_full_answer_card_keeps_original_grades():
    samples = [{"filename": "clip.mp4", "sample_number": str(i), "level": i, "duration_s": 10} for i in (2, 5)]
    with ZipFile(BytesIO(build_answer_card(samples, None))) as book:
        xml = ElementTree.fromstring(book.read("xl/workbook.xml"))
        assert xml.find(".//{*}workbookView").get("activeTab") == "1"
        for level, rows in enumerate((1, 2, 1, 1, 2), 1):
            sheet = ElementTree.fromstring(book.read(f"xl/worksheets/sheet{level}.xml"))
            assert len(sheet.findall("{*}sheetData/{*}row")) == rows


def test_local_assessment_history_restores_batches_by_mode(tmp_path):
    app = FastAPI()
    register_assessment(app, web_dir=tmp_path, jobs_dir=tmp_path, max_video_bytes=1024,
                        safe_filename=str, run_job=None, reference_metadata=None, read_report=None)
    url = "/v1/assessments"
    root = tmp_path / "_assessments"
    with TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 8000)) as client:
        assert client.get(url + "?mode=full").json() == []
        for i, (mode, state) in enumerate([("single", "completed"), ("full", "completed"), ("full", "running")]):
            batch_id = str(i) * 32
            batch = {"id": batch_id, "mode": mode, "level": 3 if mode == "single" else None,
                     "samples": [{"job_id": "private"}], "status": state, "updated_at": "2026-12-10T00:00:00Z"}
            if state == "running":
                batch["created_at"] = "2026-12-11T00:00:00Z"
            atomic_write_json(root / (batch_id + ".json"), batch)
        (root / ("a" * 32 + ".json")).write_text("invalid")
        full = client.get(url + "?mode=full").json()
        assert [item["id"] for item in full] == ["2" * 32, "1" * 32]
        assert full[0]["count"] == 1 and full[0]["status"] == "running"
        assert all("samples" not in item for item in full)
        assert client.get(url + "/" + full[0]["id"] + "/answer-card").status_code == 409
        single = client.get(url + "?mode=single").json()
        assert len(single) == 1 and single[0]["level"] == 3
        assert client.get(url + "?mode=invalid").status_code == 422
    with TestClient(app, base_url="http://localhost") as remote:
        assert remote.get(url + "?mode=full").json() == []


def test_assessment_upload_schedule_and_answer_card(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    ledger = tmp_path / "references.jsonl"
    ledger.write_text('{"job_id":"one","source_id":"7712508747834199065","member":"原片/001.mp4"}\n')
    monkeypatch.setenv("ASSESSMENT_REFERENCE_MAP", str(ledger))
    monkeypatch.setenv("ASSESSMENT_LEVEL4_WORKERS", "2")
    lock = Lock()
    first_workers = Barrier(8, timeout=5)
    in_progress = peak = 0
    events = []

    def run_job(source, job_id):
        nonlocal in_progress, peak
        with lock:
            in_progress += 1
            peak = max(peak, in_progress)
            events.append(int(source.read_bytes()))
            wait_for_group = len(events) <= 8
        if wait_for_group:
            first_workers.wait()
        sleep(0.004)
        atomic_write_json(source.parent.parent / "output" / "manifest.json", {"media": {"duration_s": 10}})
        atomic_write_json(jobs / job_id / "status.json", {"status": "completed"})
        with lock:
            in_progress -= 1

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
        for number in range(50):
            for level in reversed(grades):
                archive.writestr(f"输入/{grades[level]}/S{number:03d}.mp4", str(level))
        archive.writestr("输入/manifest.json", "not a grade manifest")
        archive.writestr("样本清单.json", "ignored")
        archive.writestr("__MACOSX/._S001.mp4", "ignored")
    with TestClient(app) as client:
        assert client.get("/v1/assessments/config").json()["workers"] == {str(level): 8 for level in grades}
        response = client.post("/v1/assessments", data={"mode": "full"},
                               files={"files": ("all.zip", zipped.getvalue())})
        assert response.status_code == 202, response.text
        url = "/v1/assessments/" + response.json()["id"]
        full = client.get(url).json()
        assert full["status"] == "completed"
        assert len(full["samples"]) == 250
        assert {sample["hit"]["id"] for sample in full["samples"]} == {"one"}
        assert all(sample["level"] is None for sample in full["samples"])
        assert set(events[:8]) == set(grades)
        assert peak == 8
        card = client.get(url + "/answer-card")
        assert card.status_code == 200
        assert 'attachment; filename="assessment-' + full["id"] + '.xlsx"' == card.headers["content-disposition"]
        namespace = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
        with ZipFile(BytesIO(card.content)) as workbook:
            workbook_xml = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
            assert [tab.get("name") for tab in workbook_xml.findall(".//{*}sheet")] == ["全量考核"]
            assert workbook_xml.find(".//{*}definedName").text == "全量考核!$A$1:$L$251"
            for part in ("xl/_rels/workbook.xml.rels", "[Content_Types].xml"):
                assert b"worksheets/sheet2" not in workbook.read(part)
            sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
            rows = sheet.findall(f"{namespace}sheetData/{namespace}row")
            assert len(rows) == 251
            cells = {cell.get("r"): "".join(cell.itertext()) for cell in rows[1]}
            assert cells["A2"] == "输入/T5/S000"
            assert cells["C2"] == "7712508747834199065"
            assert cells["E2"] == "原片/001.mp4"
            assert cells["F2"] == ""
            assert cells["L2"] == "1.5"
        peak = 0
        events.clear()
        ledger.write_text('{"job_id":"one","source_id":"123"}\n')
        files = [("files", (f"S{i:03d}.mp4", b"5")) for i in range(50)]
        response = client.post("/v1/assessments", data={"mode": "single", "level": "五级"}, files=files)
        assert response.status_code == 202, response.text
        single = client.get("/v1/assessments/" + response.json()["id"]).json()
        assert single["status"] == "completed"
        assert len(single["samples"]) == 50
        assert all(sample["level"] == 5 for sample in single["samples"])
        assert peak == 8
        with ZipFile(BytesIO(client.get("/v1/assessments/" + single["id"] + "/answer-card").content)) as book:
            sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet5.xml"))
            assert sheet.find('.//{*}c[@r="L2"]/{*}v').text == "10"
        assert all(s["hit"]["show_id"] == "123" and not s["hit"]["relative_path"] and not s["warnings"]
                   for s in single["samples"])
        snapshot = jobs / single["samples"][0]["job_id"] / "assessment-result.json"
        saved = json.loads(snapshot.read_text())
        saved["warnings"] = ["其他提示", "缺少考核原剧 ID 或原片相对路径"]
        atomic_write_json(snapshot, saved)
        batch_url = "/v1/assessments/" + single["id"]
        assert client.get(batch_url).json()["samples"][0]["warnings"] == ["其他提示"]
        saved["hit"]["show_id"] = None
        atomic_write_json(snapshot, saved)
        assert client.get(batch_url).json()["samples"][0]["warnings"] == ["其他提示", "缺少考核原剧 ID"]
        assert client.post("/v1/assessments", data={"mode": "single", "level": "5"}, files=files[:-1]).status_code == 202


def test_variable_size_assessments_and_arbitrary_filenames(tmp_path, monkeypatch):
    monkeypatch.setenv("ASSESSMENT_REFERENCE_MAP", str(tmp_path / "missing.jsonl"))
    app = FastAPI()

    def run_job(source, job_id):
        atomic_write_json(tmp_path / job_id / "output" / "manifest.json", {"media": {"duration_s": 10}})
        atomic_write_json(tmp_path / job_id / "status.json", {"status": "completed"})

    register_assessment(app, web_dir=tmp_path, jobs_dir=tmp_path, max_video_bytes=1024,
                        safe_filename=str, run_job=run_job, reference_metadata=lambda _: None,
                        read_report=lambda _: {"hits": []})
    endpoint = "/v1/assessments"
    with TestClient(app) as client:
        def submit(fields, files):
            response = client.post(endpoint, data=fields, files=files)
            assert response.status_code == 202, response.text
            url = endpoint + "/" + response.json()["id"]
            batch = client.get(url).json()
            assert batch["status"] == "completed"
            assert all(row["status"] == "completed" for row in batch["samples"])
            return url, batch["samples"]

        single = {"mode": "single", "level": "3"}
        _, samples = submit(single, [("files", ("one.mp4", b"v"))])
        assert len(samples) == 1 and samples[0]["level"] == 3

        # Browser uploads include a separate path field for every video.
        names = [f"clip_{i}.mp4" for i in range(1001)]
        parts = [part for name in names for part in (("files", (name, b"v")), ("paths", (None, "三级/" + name)))]
        _, samples = submit(single, parts)
        assert [s["filename"] for s in samples] == names

        names = ["L5_001.mp4", "随拍.mp4", "T4_002.mp4"]
        url, samples = submit({"mode": "full"}, [("files", (name, b"v")) for name in names])
        assert [s["filename"] for s in samples] == names
        assert all(s["level"] is None for s in samples)
        with ZipFile(BytesIO(client.get(url + "/answer-card").content)) as book:
            sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
            assert len(sheet.findall("{*}sheetData/{*}row")) == 4
        _, samples = submit({"mode": "full", "level": "invalid"}, [
            ("files", ("T4_1.mp4", b"v")), ("paths", (None, "一级/T4_1.mp4")),
            ("files", ("manifest.json", b"invalid")), ("paths", (None, "manifest.json")),
        ])
        assert samples[0]["level"] is None
        assert client.post(endpoint, data={"mode": "full"}, files={"files": ("note.txt", b"x")}).status_code == 422

        for invalid in [[("note.txt", b"x")], [("T4_1.mp4", b"x")], [("a.mp4", b"x"), ("a.mp4", b"y")]]:
            assert client.post(endpoint, data=single, files=[("files", f) for f in invalid]).status_code == 422
        assert client.post(endpoint, data=single, files={"files": ("big.mp4", b"x" * 1025)}).status_code == 413
