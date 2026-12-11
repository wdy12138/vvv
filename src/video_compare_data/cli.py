from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from . import config as release_config
from .comparison import ReferenceLibrary
from .config import AnalysisConfig, ServiceConfig, load_config
from .hls import read_episode_streams
from .isc21_backfill import backfill_isc21
from .pipeline import VideoAnalysisPipeline
from .storage import RemoteStorage
from .text_search import TextIndex
from .vector_search import MilvusFrameIndex


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-data",
        description="Extract comparison-ready visual, subtitle, ASR and OCR data from a video.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser("analyze", help="analyze one video")
    analyze.add_argument("video", type=Path)
    analyze.add_argument("--output", "-o", type=Path, required=True)
    analyze.add_argument("--visual-fps", type=float, default=None)
    analyze.add_argument("--ocr-interval", type=float, default=None)
    analyze.add_argument("--asr-backend", choices=["whisper", "whisper.cpp", "none"], default=None)
    analyze.add_argument(
        "--asr-policy", choices=["always", "if_no_subtitle", "never"], default=None
    )
    analyze.add_argument("--asr-model", default=None)
    analyze.add_argument("--asr-language", default=None)
    analyze.add_argument("--ocr-backend", choices=["vision", "bailian", "none"], default=None)
    analyze.add_argument("--ocr-languages", default=None)
    analyze.add_argument("--ocr-region", help="auto, or a subtitle crop as x,y,width,height fractions")
    analyze.add_argument("--ocr-light-text", action=argparse.BooleanOptionalAction, default=None)
    analyze.add_argument("--separate-bgm", action=argparse.BooleanOptionalAction, default=None)
    analyze.add_argument("--discard-frames", action="store_true")
    index = subparsers.add_parser("index-visual", help="populate the configured Milvus collections from the reference library")
    index.add_argument("--rebuild", action="store_true", help="upsert all reference frames even if previously indexed")
    index.add_argument("--offline-media", action="store_true", help="read indexed source frames from the offline media disk")
    index.add_argument("--fuse-isc21-mps", action="store_true",
                       help="fuse ISC21 convolutions and batch normalization on MPS during indexing; FP32 rounding may differ")
    isc21 = subparsers.add_parser("index-isc21", help="backfill missing ISC21 vectors in the existing reference library")
    isc21.add_argument("--fuse-isc21-mps", action="store_true",
                       help="fuse ISC21 convolutions and batch normalization on MPS during indexing; FP32 rounding may differ")
    subparsers.add_parser("migrate-storage", help="copy the local catalog, completed media and reports to MySQL and S3")
    streams = subparsers.add_parser("import-reference-streams", help="import episode M3U8 URLs from the source catalog CSV")
    streams.add_argument("csv", type=Path)
    subparsers.add_parser("index-text", help="backfill the video dialogue FTS5 and BGE index")
    audit = subparsers.add_parser("compare-text", help="compare SQLite and MySQL text retrieval on completed jobs")
    audit.add_argument("job_ids", nargs="+")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        load_config()
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    if args.command == "import-reference-streams":
        try:
            storage = RemoteStorage.from_env()
            if storage is None:
                raise ValueError("请使用参考库的 MySQL 和对象存储配置")
            result = storage.import_reference_streams(read_episode_streams(args.csv))
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1
        print(json.dumps({"ok": True} | result))
        return 0
    if args.command in {"index-visual", "index-isc21", "index-text", "migrate-storage", "compare-text"}:
        try:
            jobs = ServiceConfig.from_env().jobs_dir
            storage = RemoteStorage.from_env()
            path = Path(os.getenv("REFERENCE_DB", str(jobs.parent / "reference-library.sqlite3")))
            if args.command == "migrate-storage":
                if storage is None:
                    raise ValueError("请配置 MySQL 和对象存储")
                result = storage.migrate(ReferenceLibrary(path), jobs)
            elif args.command in {"index-text", "compare-text"}:
                index = TextIndex.from_env(jobs)
                if index is None:
                    raise ValueError("请配置 TEXT_INDEX_PATH 或 BGE_MODEL_DIR")
                mode = "shadow" if args.command == "compare-text" else os.getenv("TEXT_LEXICAL_MODE", "fts5")
                if args.command == "compare-text" and storage is None:
                    raise ValueError("对比字面检索需要配置 MySQL")
                index.configure_mysql(storage, mode)
                frames = MilvusFrameIndex.from_env(jobs, asset_locations=storage is not None) if args.command == "compare-text" else None
                library = ReferenceLibrary(path, frames, storage=storage, text_index=index, prefer_hls=True,
                                           text_sources=release_config.runtime_text_sources())
                count, ready = library.sync_text_index()
                if not ready:
                    raise ValueError("FTS5 已写入，部分 BGE 索引等待重试")
                mysql_count = index.sync_mysql()
                if args.command == "compare-text":
                    reports = []
                    for job_id in dict.fromkeys(args.job_ids):
                        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
                            raise ValueError("任务 ID 必须是 32 位小写十六进制")
                        job = storage.get_job(job_id)
                        if job is None or job.get("status") != "completed" or job.get("kind") == "reference":
                            raise ValueError(f"需要已完成的待检视频任务 {job_id}")
                        manifest = json.loads((jobs / job_id / "output" / "manifest.json").read_text(encoding="utf-8"))
                        reports.append(library.compare(manifest, job_id, audit_lexical=True))
                    result = {"indexed_mysql_episodes": mysql_count, "reports": reports}
                else:
                    result = {"indexed_episodes": count, "indexed_mysql_episodes": mysql_count,
                              "text_backend": index.lexical_backend + ("+bge" if index.encoder else ""),
                              "bge_vector_store": "milvus" if index.vector_index else None}
            else:
                index = MilvusFrameIndex.from_env(jobs, asset_locations=storage is not None,
                                                  fuse_isc21_mps=args.fuse_isc21_mps)
                if index is None:
                    raise ValueError("请配置 MILVUS_URI")
                if args.command == "index-isc21":
                    count = backfill_isc21(index, path, storage)
                else:
                    library = ReferenceLibrary(path, index, storage=storage, prefer_hls=not args.offline_media)
                    count = library.sync_index(rebuild=args.rebuild)
                result = {"indexed_episodes": count}
            print(json.dumps({"ok": True} | result))
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1
        return 0
    if args.command == "analyze":
        config = AnalysisConfig.from_env()
        if args.visual_fps is not None:
            config.visual_fps = args.visual_fps
        asr_options = {
            "asr_backend": args.asr_backend,
            "asr_policy": args.asr_policy,
            "asr_model": args.asr_model,
            "asr_language": args.asr_language,
            "asr_separate_bgm": args.separate_bgm,
        }
        ocr_options = {
            "ocr_backend": args.ocr_backend,
            "ocr_interval_s": args.ocr_interval,
            "ocr_languages": args.ocr_languages,
            "ocr_region": args.ocr_region,
            "ocr_light_text": args.ocr_light_text,
        }
        if release_config.ASR_RELEASED:
            for field, value in asr_options.items():
                if value is not None:
                    setattr(config, field, value)
            if args.separate_bgm is not None:
                config.asr_auto_bgm = False
        if release_config.OCR_RELEASED:
            for field, value in ocr_options.items():
                if value is not None:
                    setattr(config, field, value)
        if args.discard_frames:
            config.keep_frames = False
        try:
            manifest = VideoAnalysisPipeline(config).analyze(args.video, args.output)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "ok": True,
                    "job_id": manifest["job_id"],
                    "manifest": str((args.output / "manifest.json").resolve()),
                    "warnings": manifest["warnings"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
