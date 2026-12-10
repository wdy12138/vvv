import importlib
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "form",
    [
        {},
        {"enable_ocr": "true", "enable_asr": "true"},
        {"ocr_region": "0,0.7,1,0.25", "separate_bgm": "true"},
        {"library_title": "测试短剧", "enable_ocr": "true", "enable_asr": "true"},
    ],
)
def test_upload_uses_visual_only_configuration(tmp_path, form):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}", encoding="utf-8")
    env = {
        "VIDEO_DATA_CONFIG": str(config_path),
        "JOBS_DIR": str(tmp_path / "jobs"),
        "OCR_BACKEND": "tesseract",
        "ASR_BACKEND": "whisper.cpp",
        "ASR_POLICY": "if_no_subtitle",
    }
    with patch.dict(os.environ, env, clear=True):
        api = importlib.import_module("video_compare_data.api")
        with (
            patch.object(api, "VideoAnalysisPipeline") as pipeline,
            patch.object(api.ReferenceLibrary, "compare", return_value={"hits": [], "warnings": []}) as compare,
            patch.object(api.ReferenceLibrary, "add"),
            patch.object(api.ReferenceLibrary, "sync_index"),
            patch.object(api.ReferenceLibrary, "sync_text_index") as sync_text,
            TestClient(api.create_app()) as client,
        ):
            pipeline.return_value.analyze.return_value = {}
            upload = client.post("/v1/jobs", data=form, files={"video": ("query.mp4", b"stub", "video/mp4")})
            assert upload.status_code == 202
            assert client.get(upload.json()["status_url"]).json()["status"] == "completed"
            sync_text.assert_not_called()
            if "library_title" not in form:
                assert compare.call_args.kwargs["visual_only"]

    analysis = pipeline.call_args.args[0]
    assert analysis.ocr_backend == analysis.asr_backend == "none"
    assert analysis.asr_policy == "never"
    assert not analysis.extract_audio_track
    assert not analysis.extract_embedded_subtitles
