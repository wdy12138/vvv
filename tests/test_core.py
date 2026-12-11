from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from video_compare_data.config import AnalysisConfig, load_config
from video_compare_data.audio_bgm import detect_bgm
from video_compare_data.ffmpeg_service import FFmpegService, parse_subtitle_file
from video_compare_data.hls import read_episode_streams
from video_compare_data.ocr_service import OCRService
from video_compare_data.pipeline import VideoAnalysisPipeline, _build_text_windows
from video_compare_data.storage import LOCAL_MEDIA_BUCKET, RemoteStorage
from video_compare_data.utils import normalize_text, simhash64


class ReferenceStreamTest(unittest.TestCase):
    def test_source_csv_uses_episode_number_even_when_rows_are_out_of_order(self):
        import csv

        streams = [{"sort": 2, "m3u8_url": "https://example.com/2.m3u8"},
                   {"sort": 1, "m3u8_url": "https://example.com/1.m3u8"}]
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "catalog.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["短剧ID", "集数", "分集JSON"])
                writer.writerow(["10072", 2, json.dumps(streams)])
            self.assertEqual(read_episode_streams(source), [
                ("10072", "2", "https://example.com/2.m3u8"),
                ("10072", "1", "https://example.com/1.m3u8"),
            ])

    def test_offline_uses_disk_and_online_reads_hls_without_disk(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            raw = root / "001.mp4"
            raw.write_bytes(b"reference")
            asset = {"bucket": LOCAL_MEDIA_BUCKET, "object_key": raw.name, "filename": raw.name,
                     "size_bytes": raw.stat().st_size, "object_version": str(raw.stat().st_mtime_ns),
                     "hls_url": "https://example.com/1.m3u8"}
            storage = RemoteStorage.__new__(RemoteStorage)
            storage.local_media_dir = root
            self.assertEqual(storage.materialize(asset, root / "scratch"), raw)
            storage.local_media_dir = None

            def remux(url, destination, **_):
                self.assertEqual(url, asset["hls_url"])
                destination.write_bytes(b"from stream")

            with patch("video_compare_data.storage.remux_episode", side_effect=remux) as convert:
                result = storage.materialize(asset, root / "scratch", prefer_hls=True)
                self.assertEqual(result.read_bytes(), b"from stream")
                convert.assert_called_once()


class BailianOCRTest(unittest.TestCase):
    @patch("video_compare_data.config.OCR_RELEASED", True)
    def test_yaml_config_and_timestamped_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "test.yaml"
            config_path.write_text(
                "ocr:\n  backend: bailian\n  base_url: https://test.cn-beijing.maas.aliyuncs.com/compatible-mode/v1\n"
                "  api_key: test-key\n",
                encoding="utf-8",
            )
            paths = [root / f"frame_{i}.jpg" for i in range(2)]
            for path in paths:
                path.write_bytes(b"test")
            with patch.dict(os.environ, {"VIDEO_DATA_CONFIG": str(config_path)}):
                os.environ.pop("DASHSCOPE_API_KEY", None)
                load_config()
                config = AnalysisConfig.from_env()
                config.validate()
                with patch("video_compare_data.ocr_service.HTTPSConnection") as connect:
                    response = connect.return_value.getresponse.return_value
                    response.status = 200
                    response.read.side_effect = [
                        json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}).encode()
                        for text in ("<NO_TEXT>", "今天下午三点去车站")
                    ]
                    frames, segments, metadata, warnings = OCRService(config).recognize(paths, 3.0)
        request = connect.return_value.request.call_args
        self.assertEqual(request.args, ("POST", "/compatible-mode/v1/chat/completions"))
        self.assertEqual(request.kwargs["headers"]["Authorization"], "Bearer test-key")
        payload = json.loads(request.kwargs["body"])
        self.assertEqual(payload["model"], "qwen3.5-ocr")
        self.assertEqual(payload["messages"][0]["content"][0]["image_url"]["url"], "data:image/jpeg;base64,dGVzdA==")
        self.assertEqual([frame["timestamp_s"] for frame in frames], [0.0, 3.0])
        self.assertEqual(len(segments), 1)
        self.assertEqual((segments[0]["start_s"], segments[0]["end_s"]), (3.0, 6.0))
        self.assertEqual(segments[0]["source"], "ocr")
        self.assertEqual(metadata["status"], "completed")
        self.assertNotIn("bailian_ocr_base_url", config.to_dict())
        self.assertNotIn("test-key", json.dumps(config.to_dict()))
        self.assertEqual(warnings, [])

    def test_provider_failure_stops_remaining_requests(self):
        config = AnalysisConfig(
            ocr_backend="bailian", bailian_ocr_base_url="https://test.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
        )
        with tempfile.TemporaryDirectory() as temporary:
            frame = Path(temporary) / "frame.jpg"
            frame.write_bytes(b"test")
            with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "test-key"}):
                with patch("video_compare_data.ocr_service.HTTPSConnection") as connect:
                    failed = MagicMock(status=401)
                    connect.return_value.getresponse.return_value = failed
                    frames, segments, metadata, warnings = OCRService(config).recognize([frame, frame], 3.0)
        connect.return_value.request.assert_called_once()
        failed.read.assert_not_called()
        self.assertEqual((frames, segments), ([], []))
        self.assertEqual(metadata["status"], "failed")
        self.assertEqual(warnings, ["Bailian OCR stopped at frame 1: HTTP 401"])


class SubtitleRegionOCRTest(unittest.TestCase):
    def test_vision_keeps_frame_indices_after_partial_failure_and_applies_crop_threshold(self):
        paths = [Path(f"frame-{i}.jpg") for i in range(3)]
        raw_frames = [
            {"lines": []},
            None,
            {"lines": [{"text": " 台词 ", "confidence": 30.5, "bbox": [0, 0, 30, 12]}]},
        ]
        service = OCRService(AnalysisConfig(ocr_backend="vision", ocr_region="0,0.6,1,0.3"))
        with (
            patch.object(service, "_subtitle_frames", return_value=([0, 1, 2], [])),
            patch("video_compare_data.ocr_service.recognize_with_vision",
                  return_value=(raw_frames, {"status": "partial"}, ["frame failed"])) as adapter,
        ):
            frames, segments, metadata, warnings = service.recognize(paths, 3.0)
        adapter.assert_called_once_with(paths, "zh-Hans+en-US", 8, service.config.command_timeout_s)
        self.assertEqual([(frame["frame_index"], frame["text"]) for frame in frames], [(0, ""), (2, "台词")])
        self.assertEqual(segments[0]["start_s"], 6.0)
        self.assertEqual(metadata["recognition_frame_count"], 2)
        self.assertEqual(warnings, ["frame failed"])

    def test_auto_crop_ignores_static_watermark_and_falls_back_for_moving_subtitles(self):
        service = OCRService(AnalysisConfig(ocr_region="auto"))
        paths = [Path(f"frame-{i}.jpg") for i in range(6)]
        for moving in (False, True):
            with self.subTest(moving=moving):
                results = []
                for index in range(len(paths)):
                    top = 170 if moving and index >= 3 else 810
                    results.append({"lines": [
                        {"bbox": [5, 20, 150, 60], "text": "静态水印"},
                        {"bbox": [150, top, 420, top + 35], "text": f"这是一条变化的字幕{index}"},
                    ]})
                with patch.object(service, "_recognize_vision", return_value=(results, {}, [])):
                    region, reason = service.locate_subtitles(paths, 640, 1000)
                if moving:
                    self.assertIsNone(region)
                    self.assertIn("multiple", reason)
                else:
                    self.assertIsNone(reason)
                    self.assertLess(region[1], 0.81)
                    self.assertGreater(region[1] + region[3], 0.845)

    def test_reused_frames_keep_original_timestamps(self):
        config = AnalysisConfig(ocr_backend="bailian", ocr_region="0.08,0.68,0.84,0.25")
        service = OCRService(config)
        paths = [Path(f"frame-{i}.jpg") for i in range(4)]
        results = [
            {"text": text, "confidence": None, "lines": []}
            for text in ("今天下午三点去车站", "晚上六点回家吃饭")
        ]
        with patch.object(service, "_subtitle_frames", return_value=([0, 0, 2, 2], [])):
            with patch.object(service, "_recognize_bailian", return_value=(results, {"status": "completed"}, [])) as ocr:
                frames, segments, metadata, warnings = service.recognize(paths, 0.5)
        ocr.assert_called_once_with([paths[0], paths[2]])
        self.assertEqual([frame["timestamp_s"] for frame in frames], [0, 0.5, 1.0, 1.5])
        self.assertEqual([(s["start_s"], s["end_s"]) for s in segments], [(0, 1.0), (1.0, 2.0)])
        self.assertEqual(metadata["recognition_frame_count"], 2)
        self.assertEqual(warnings, [])


class TextHelpersTest(unittest.TestCase):
    def test_normalize_and_simhash(self):
        self.assertEqual(normalize_text("你好，World！ 123"), "你好world123")
        self.assertEqual(simhash64("相同的台词"), simhash64("相同 的 台词！"))
        self.assertIsNone(simhash64(""))

    def test_subtitle_parser(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sample.vtt"
            path.write_text(
                "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\n<b>你好</b>\n\n"
                "00:08.000 --> 00:12.250 line:90%\n下一段对白\n\n",
                encoding="utf-8",
            )
            result = parse_subtitle_file(path, "embedded_subtitle", 2)
        self.assertEqual(result[0]["text"], "你好")
        self.assertEqual(result[0]["start_s"], 1.0)
        self.assertEqual(result[0]["end_s"], 2.5)
        self.assertEqual([result[1][key] for key in ("text", "start_s", "end_s")], ["下一段对白", 8., 12.25])

    def test_text_windows(self):
        timeline = [
            {"id": "sub-1", "start_s": 5.0, "end_s": 10.0, "text": "第一句", "source": "embedded_subtitle"},
            {"id": "ocr-1", "start_s": 20.0, "end_s": 23.0, "text": "画面字", "source": "ocr"},
        ]
        windows = _build_text_windows(timeline, 40.0, 30.0, 17.0)
        self.assertEqual(len(windows), 3)
        self.assertIn("sub-1", windows[0]["segment_ids"])
        self.assertIn("ocr", windows[0]["sources"])


@unittest.skipUnless(find_spec("numpy"), "BGM detection requires NumPy")
class BackgroundMusicTest(unittest.TestCase):
    def test_music_and_speech_must_overlap_in_sustained_windows(self):
        with tempfile.TemporaryDirectory() as directory:
            wav = Path(directory) / "speech.wav"
            with wave.open(str(wav), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(b"\x01\x00" * (12 * 16000))
            def scores(music, speech):
                return [SimpleNamespace(name="Music", prob=music), SimpleNamespace(name="Speech", prob=speech)]

            cases = [
                ([scores(.95, .05), scores(.04, .95), scores(.01, .90)], "no_overlap", 0, 3),
                ([scores(.88, .95), scores(.84, .90)], "overlap", 2, 2),
            ]
            for responses, status, overlap, tested in cases:
                with self.subTest(status=status):
                    with patch("video_compare_data.audio_bgm._load_tagger") as setup:
                        setup.return_value.compute.side_effect = responses
                        result = detect_bgm(wav, Path(directory))
                    self.assertEqual(result, {"status": status, "overlap_windows": overlap, "windows_tested": tested})


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is required")
class PipelineIntegrationTest(unittest.TestCase):
    def test_cli_keeps_recognizers_closed_with_legacy_options(self):
        from video_compare_data.cli import main

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "config.yaml"
            config_path.write_text("ocr:\n  backend: bailian\nasr:\n  auto_bgm: true\n")
            with (
                patch.dict(os.environ, {"VIDEO_DATA_CONFIG": str(config_path), "ASR_BACKEND": "whisper",
                                        "ASR_POLICY": "always", "OCR_VISION_WORKERS": "obsolete"}),
                patch("video_compare_data.cli.VideoAnalysisPipeline") as pipeline,
                patch("builtins.print"),
            ):
                pipeline.return_value.analyze.return_value = {"warnings": [], "job_id": "job"}
                self.assertEqual(main(["analyze", "input.mp4", "-o", str(root / "output"), "--ocr-backend", "vision",
                                       "--ocr-region", "auto", "--asr-backend", "whisper.cpp", "--separate-bgm"]), 0)
                config = pipeline.call_args.args[0]
                self.assertEqual((config.ocr_backend, config.asr_backend, config.asr_policy), ("none", "none", "never"))
                self.assertIsNone(config.ocr_region)
                self.assertFalse(config.asr_separate_bgm)
                self.assertFalse(config.asr_auto_bgm)

    def test_asr_and_ocr_can_run_at_the_same_time(self):
        asr_started = Event()
        ocr_started = Event()

        def transcribe(audio_path, output_dir):
            asr_started.set()
            self.assertTrue(ocr_started.wait(5))
            return [], {"status": "completed"}, []

        def recognize(paths, interval):
            ocr_started.set()
            self.assertTrue(asr_started.wait(5))
            return [], [], {"status": "completed"}, []

        config = AnalysisConfig(asr_backend="whisper.cpp", asr_policy="always", ocr_backend="vision")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.mp4"
            source.touch()
            with (
                patch("video_compare_data.pipeline.FFmpegService") as ffmpeg,
                patch("video_compare_data.pipeline.tool_version", return_value=None),
                patch("video_compare_data.pipeline.ASRService.transcribe", side_effect=transcribe),
                patch.object(OCRService, "recognize", side_effect=recognize),
            ):
                ffmpeg.return_value.probe.return_value = {
                    "video_streams": [{}], "audio_streams": [{"sample_rate": 16000}], "duration_s": 1.0,
                }
                ffmpeg.return_value.extract_audio.return_value = root / "output/audio/mono_16k.wav"
                ffmpeg.return_value.has_audio_timestamp_discontinuity.return_value = False
                ffmpeg.return_value.extract_analysis_frames.return_value = ([], [])
                manifest = VideoAnalysisPipeline(config).analyze(source, root / "output")

        self.assertEqual(manifest["asr"]["status"], "completed")
        self.assertEqual(manifest["ocr"]["status"], "completed")

    def test_audio_extraction_preserves_delayed_start_and_timestamp_gap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "input.mkv"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=size=64x64:rate=25:duration=3",
                    "-f", "lavfi", "-i", "sine=sample_rate=16000:duration=2",
                    "-af", "asetpts='PTS+0.5/TB+if(gte(N,8192),0.5/TB,0)'",
                    "-c:v", "mpeg4", "-c:a", "pcm_s16le", str(source),
                ],
                check=True,
            )
            output = root / "output.wav"
            ffmpeg = FFmpegService(AnalysisConfig())
            self.assertTrue(ffmpeg.has_audio_timestamp_discontinuity(source, 16000))
            self.assertEqual(ffmpeg.extract_audio(source, output), output)
            with wave.open(str(output)) as audio:
                self.assertEqual(audio.getframerate(), 16000)
                self.assertAlmostEqual(audio.getnframes() / audio.getframerate(), 3.0, places=2)
                for start_s, silent in ((0.2, True), (0.8, False), (1.2, True), (1.8, False)):
                    with self.subTest(start_s=start_s):
                        audio.setpos(int(start_s * audio.getframerate()))
                        self.assertEqual(not any(audio.readframes(1600)), silent)

    def test_minimal_video(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / "input.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=blue:s=320x240:r=25:d=2",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=2",
                    "-shortest",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    str(video),
                ],
                check=True,
            )
            config = AnalysisConfig(asr_backend="none", asr_policy="never", ocr_backend="none")
            manifest = VideoAnalysisPipeline(config).analyze(video, root / "output", job_id="test-job")
            saved = json.loads((root / "output" / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual(saved["job_id"], "test-job")
            self.assertGreaterEqual(saved["visual"]["frame_count"], 1)
            self.assertFalse(saved["media"]["audio_timeline_discontinuity"])
            self.assertTrue(saved["visual"]["frames"][0]["dhash64"])
            self.assertTrue((root / "output" / "audio" / "mono_16k.wav").exists())

            ocr_inputs = []

            def recognize(paths, interval):
                ocr_inputs.extend(paths)
                self.assertTrue(all(path.is_file() for path in paths))
                cue = {"source": "ocr", "text": "仓库北门第三块砖下面藏着一把钥匙", "start_s": 0, "end_s": 2}
                return [{"path": paths[0], "timestamp_s": 0}], [cue], {"status": "completed"}, []

            discard = replace(config, keep_frames=False, ocr_backend="vision")
            with patch.object(OCRService, "recognize", side_effect=recognize):
                cleaned = VideoAnalysisPipeline(discard).analyze(video, root / "discarded")
            self.assertFalse((root / "discarded" / "frames").exists())
            self.assertTrue(ocr_inputs)
            self.assertTrue(all(not path.exists() for path in ocr_inputs))
            self.assertEqual(cleaned["visual"]["frames"],
                             [frame | {"path": None} for frame in saved["visual"]["frames"]])
            self.assertIsNone(cleaned["ocr"]["frames"][0]["path"])
            self.assertEqual(cleaned["text_timeline"][0]["text"], "仓库北门第三块砖下面藏着一把钥匙")

            with (
                patch("video_compare_data.pipeline.detect_bgm", return_value={"status": "no_overlap"}) as detector,
                patch("video_compare_data.pipeline.separate_dialogue") as separator,
                patch("video_compare_data.pipeline.ASRService.transcribe", return_value=([], {"status": "completed"}, [])),
            ):
                auto = replace(config, keep_frames=False, asr_backend="whisper.cpp", asr_policy="always", asr_auto_bgm=True)
                dry = VideoAnalysisPipeline(auto).analyze(video, root / "auto-bgm")
                self.assertEqual(dry["asr"]["bgm_detection"]["status"], "no_overlap")
                self.assertIn("bgm_detection_s", dry["timings"])
                detector.assert_called_once()
                separator.assert_not_called()


if __name__ == "__main__":
    unittest.main()
