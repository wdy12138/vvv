from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from .sscd import DecodedFrames, ISC21Encoder, SSCDEncoder


MAX_DHASH_DISTANCE = 9
SSCD_GEOMETRY_MAX_RELAXATION = .08
SSCD_SHORT_QUERY_MAX_SECONDS = 20
logger = logging.getLogger(__name__)


def fingerprint_values(frames: list[dict], field: str):
    counts = Counter(frame.get(field) for frame in frames)
    limit = max(4, math.ceil(len(frames) * .18))
    for frame in frames:
        value = frame.get(field)
        if value and counts[value] <= limit and 0 < int(value, 16) < (1 << 64) - 1:
            yield frame, bytes.fromhex(value)


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


class MilvusFrameIndex:
    def __init__(self, uri: str, jobs_dir: Path):
        prefix = os.getenv("MILVUS_COLLECTION_PREFIX", "video_compare")
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,79}", prefix):
            raise ValueError("MILVUS_COLLECTION_PREFIX 应为不超过 80 字符的集合名前缀")
        self.uri = uri
        self.jobs_dir = jobs_dir
        self.prefix = prefix
        self.asset_locations = False
        self.resolve_source = None
        self.binary_name = prefix + "_dhash_v1"
        self.binary_type = os.getenv("MILVUS_DHASH_INDEX", "BIN_IVF_FLAT")
        if self.binary_type not in {"BIN_FLAT", "BIN_IVF_FLAT"}:
            raise ValueError("MILVUS_DHASH_INDEX 应为 BIN_FLAT 或 BIN_IVF_FLAT")
        self.top_k = int(os.getenv("MILVUS_TOP_K", "40"))
        self.sscd_min_score = float(os.getenv("SSCD_MIN_SCORE", "0.75"))
        self.sscd_candidate_score = float(os.getenv("SSCD_GEOMETRY_MIN_SCORE", str(self.sscd_min_score)))
        if not 1 <= self.top_k <= 512 or not 0 < self.sscd_candidate_score <= self.sscd_min_score <= 1:
            raise ValueError("MILVUS_TOP_K 应在 1～512，SSCD_GEOMETRY_MIN_SCORE 应大于 0 且不超过 SSCD_MIN_SCORE（最大 1）")
        self.sscd_fallback_score = self.sscd_candidate_score
        if self.sscd_candidate_score < self.sscd_min_score:
            self.sscd_fallback_score = max(0., self.sscd_candidate_score - SSCD_GEOMETRY_MAX_RELAXATION)
        self.model_path = os.getenv("SSCD_MODEL")
        self.isc21_model_path = os.getenv("ISC21_MODEL")
        self.isc21_min_score = float(os.getenv("ISC21_MIN_SCORE", "0.65"))
        self.isc21_candidate_score = float(os.getenv("ISC21_GEOMETRY_MIN_SCORE", "0.45"))
        if not 0 < self.isc21_candidate_score < self.isc21_min_score <= 1:
            raise ValueError("ISC21_GEOMETRY_MIN_SCORE 必须大于 0 且小于 ISC21_MIN_SCORE（最大 1）")
        self.client = None
        self.encoder = None
        self.isc21_encoder = None
        self.fuse_isc21_mps = False
        self.sscd_name = None
        self.isc21_name = None
        self.isc21_key = ""
        self.key = ""
        self.binary_key = ""
        self.created_keys = set()

    @classmethod
    def from_env(cls, jobs_dir: Path, *, asset_locations: bool = False, fuse_isc21_mps: bool = False):
        uri = os.getenv("MILVUS_URI")
        if os.getenv("SSCD_MODEL") and not uri:
            raise ValueError("配置 SSCD_MODEL 时需同时配置 MILVUS_URI")
        if os.getenv("ISC21_MODEL") and not uri:
            raise ValueError("配置 ISC21_MODEL 时需同时配置 MILVUS_URI")
        if not uri:
            return None
        index = cls(uri, jobs_dir)
        index.asset_locations = asset_locations
        index.fuse_isc21_mps = fuse_isc21_mps
        if asset_locations:
            index.binary_name += "_asset"
        return index

    def initialize(self, *, isc21_only: bool = False) -> bool:
        if self.client is not None:
            return False
        from pymilvus import DataType, MilvusClient

        if (isc21_only or self.fuse_isc21_mps) and not self.isc21_model_path:
            raise ValueError("请配置 ISC21_MODEL")
        if not isc21_only and self.model_path and self.encoder is None:
            self.encoder = SSCDEncoder(Path(self.model_path))
            self.sscd_name = self.prefix + "_sscd_" + self.encoder.version
            if self.asset_locations:
                self.sscd_name += "_asset"
        if self.isc21_model_path and self.isc21_encoder is None:
            encoder = ISC21Encoder(Path(self.isc21_model_path))
            if self.fuse_isc21_mps:
                if encoder.device != "mps":
                    raise ValueError("ISC21 MPS 融合需要 ISC21_DEVICE=mps")
                # Folding changes FP32 rounding, so this optimization requires explicit opt-in.
                encoder.model = encoder.torch.jit.freeze(encoder.model, optimize_numerics=True)
            self.isc21_encoder = encoder
            self.isc21_name = self.prefix + "_isc21_" + self.isc21_encoder.version
            if self.asset_locations:
                self.isc21_name += "_asset"
        client = MilvusClient(
            uri=self.uri, token=os.getenv("MILVUS_TOKEN", ""),
            db_name=os.getenv("MILVUS_DB", "default"), timeout=8,
        )
        created = set()
        collections = []
        if not isc21_only:
            collections.append((self.binary_name, DataType.BINARY_VECTOR, 64, "HAMMING", self.binary_type))
            if self.sscd_name:
                collections.append((self.sscd_name, DataType.FLOAT_VECTOR, self.encoder.dimensions, "COSINE", "HNSW"))
        if self.isc21_name:
            collections.append((self.isc21_name, DataType.FLOAT_VECTOR, self.isc21_encoder.dimensions, "COSINE", "HNSW"))
        try:
            for name, vector_type, dimensions, metric, index_type in collections:
                if not client.has_collection(name, timeout=8):
                    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
                    schema.add_field("frame_id", DataType.VARCHAR, is_primary=True, max_length=96)
                    schema.add_field("episode_id", DataType.VARCHAR, max_length=64)
                    if self.asset_locations:
                        schema.add_field("video_asset_id", DataType.INT64)
                        schema.add_field("timestamp_ms", DataType.INT64)
                    else:
                        schema.add_field("timestamp_s", DataType.DOUBLE)
                    schema.add_field("vector", vector_type, dim=dimensions)
                    index = client.prepare_index_params()
                    params = {"nlist": 128} if index_type == "BIN_IVF_FLAT" else {}
                    if index_type == "HNSW":
                        params = {"M": 16, "efConstruction": 128}
                    index.add_index("vector", metric_type=metric, index_type=index_type, params=params)
                    client.create_collection(
                        name, schema=schema, index_params=index, consistency_level="Strong", timeout=45,
                    )
                    created.add(name)
                self._validate_collection(client, name, vector_type, dimensions, index_type, self.asset_locations)
                client.load_collection(name, timeout=45)
        except Exception:
            client.close()
            raise
        def index_key(sscd_name):
            return hashlib.sha256(json.dumps([self.uri, os.getenv("MILVUS_DB", "default"), self.binary_name, sscd_name]).encode()).hexdigest()

        self.binary_key = index_key(None)
        self.key = index_key(self.sscd_name)
        self.isc21_key = index_key(self.isc21_name) if self.isc21_name else ""
        self.created_keys = {self.binary_key} if self.binary_name in created else set()
        if self.sscd_name in created:
            self.created_keys.add(self.key)
        if self.isc21_name in created:
            self.created_keys.add(self.isc21_key)
        self.client = client
        return bool(created)

    @staticmethod
    def _validate_collection(client, name, vector_type, dimensions, index_type, asset_locations=False):
        fields = {item["name"]: item for item in client.describe_collection(name, timeout=8)["fields"]}
        vector = fields.get("vector", {})
        location_fields = {"video_asset_id", "timestamp_ms"} if asset_locations else {"timestamp_s"}
        if (vector.get("type") != vector_type or int(vector.get("params", {}).get("dim", 0)) != dimensions
                or not ({"frame_id", "episode_id"} | location_fields) <= fields.keys()):
            raise ValueError(f"Milvus 集合 {name} 的字段不匹配")
        indexes = client.list_indexes(name, timeout=8)
        current = [client.describe_index(name, index, timeout=8) for index in indexes]
        if not any(index.get("field_name") == "vector" and index.get("index_type") == index_type for index in current):
            raise ValueError(f"Milvus 集合 {name} 的索引与配置不匹配，请指定新的集合前缀")

    def add(self, episode_id: str, filename: str, payload: dict, *, asset_id: int | None = None) -> None:
        self.add_binary(episode_id, payload, asset_id=asset_id)
        if self.encoder is not None:
            self.add_embeddings(episode_id, filename, payload, asset_id=asset_id)
        if self.isc21_encoder is not None:
            self.add_isc21_embeddings(episode_id, filename, payload, asset_id=asset_id)

    def add_binary(self, episode_id: str, payload: dict, *, asset_id: int | None = None) -> None:
        frames = payload["frames"]
        binary = ((frame["timestamp_s"], value) for frame, value in fingerprint_values(frames, "dhash64"))
        self._upsert(self.binary_name, episode_id, binary, asset_id)

    def add_embeddings(self, episode_id: str, filename: str, payload: dict, *, asset_id: int | None = None,
                       decoded: DecodedFrames | None = None) -> int:
        return self._add_model_embeddings(self.sscd_name, self.encoder, episode_id, filename, payload, asset_id, decoded)

    def add_isc21_embeddings(self, episode_id: str, filename: str, payload: dict, *, asset_id: int | None = None,
                             decoded: DecodedFrames | None = None) -> int:
        return self._add_model_embeddings(self.isc21_name, self.isc21_encoder, episode_id, filename, payload, asset_id,
                                          decoded)

    def decode_reference(self, encoder: SSCDEncoder, episode_id: str, filename: str, payload: dict) -> DecodedFrames:
        return encoder.decode(self.jobs_dir / episode_id, filename, payload["frames"], payload["fps"],
                              resolve_source=self.resolve_source)

    def _add_model_embeddings(self, collection, encoder, episode_id, filename, payload, asset_id, decoded) -> int:
        job = self.jobs_dir / episode_id
        if decoded is None:
            media = {"resolve_source": self.resolve_source} if self.resolve_source else {}
            vectors = encoder.encode(job, filename, payload["frames"], payload["fps"], **media)
        else:
            vectors = encoder.encode_decoded(job, decoded)
        return self._upsert(collection, episode_id, vectors, asset_id)

    def _upsert(self, name, episode_id, vectors, asset_id):
        def rows():
            for index, (timestamp, vector) in enumerate(vectors):
                row = {"frame_id": f"{episode_id}:{index}", "episode_id": episode_id, "vector": vector}
                if self.asset_locations:
                    if asset_id is None:
                        raise ValueError("Milvus 帧缺少媒体资产 ID")
                    row.update(video_asset_id=asset_id, timestamp_ms=round(timestamp * 1000))
                else:
                    row["timestamp_s"] = timestamp
                yield row

        count = 0
        for batch in batches(rows(), 256):
            self.client.upsert(name, batch, timeout=25)
            count += len(batch)
        return count

    def find(self, job_id: str, filename: str, payload: dict, *, warnings: list[str] | None = None,
             query_embeddings: list | None = None, video_path: Path | None = None,
             searched_models: list[str] | None = None):
        frames = payload["frames"]
        models = [(kind, name, encoder) for kind, name, encoder in (
            ("sscd", self.sscd_name, self.encoder),
            ("isc21", self.isc21_name, self.isc21_encoder),
        ) if encoder is not None]
        if not models:
            return self._find_binary(job_id, frames)

        with ThreadPoolExecutor(max_workers=1 + len(models)) as executor:
            binary = executor.submit(self._find_binary, job_id, frames)
            descriptors = [(kind, executor.submit(
                self._find_descriptor, kind, name, encoder, job_id, filename, payload, video_path,
                retain=kind == "sscd" and query_embeddings is not None,
            )) for kind, name, encoder in models]

            # Preserve candidate and warning order regardless of when each route finishes.
            anchors = binary.result()
            for kind, descriptor in descriptors:
                try:
                    embeddings, retained = descriptor.result()
                except Exception:
                    logger.exception("%s 检索失败", kind.upper())
                    if warnings is not None:
                        if kind == "sscd" and self.isc21_encoder is None:
                            warnings.append("SSCD 暂不可用，本次画面匹配使用 dHash。")
                        else:
                            warnings.append(f"{kind.upper()} 暂不可用，保留其他画面匹配结果。")
                    continue
                if retained is not None:
                    query_embeddings.extend(retained)
                if searched_models is not None:
                    searched_models.append(kind)
                for episode, by_kind in embeddings.items():
                    for evidence, points in by_kind.items():
                        anchors[episode][evidence].extend(points)
        return anchors

    def _find_binary(self, job_id, frames):
        anchors = defaultdict(lambda: defaultdict(list))
        for field, kind in [("dhash64", "visual"), ("mirror_dhash64", "mirror")]:
            vectors = ((frame["timestamp_s"], value) for frame, value in fingerprint_values(frames, field))
            self._search(self.binary_name, kind, "HAMMING", vectors, job_id, anchors)
        return anchors

    def _find_descriptor(self, kind, name, encoder, job_id, filename, payload, video_path, *, retain):
        media = {"resolve_source": self.resolve_source} if self.resolve_source else {}
        if video_path is not None:
            media["video_path"] = video_path
        vectors = encoder.encode(self.jobs_dir / job_id, filename, payload["frames"], payload["fps"], query=True, **media)
        retained = list(vectors) if retain else None
        embeddings = defaultdict(lambda: defaultdict(list))
        self._search(name, kind, "COSINE", retained if retained is not None else vectors, job_id, embeddings,
                     collect_probes=payload.get("duration_s", float("inf")) <= SSCD_SHORT_QUERY_MAX_SECONDS)
        return embeddings, retained

    def embedding_window(self, episode_id: str, start: float, end: float) -> list:
        field = "timestamp_ms" if self.asset_locations else "timestamp_s"
        scale = 1000 if self.asset_locations else 1
        lower, upper = ((math.floor(start * scale), math.ceil(end * scale)) if self.asset_locations else (start, end))
        rows = self.client.query(
            self.sscd_name,
            filter=f"episode_id == {json.dumps(episode_id)} and {field} >= {lower!r} and {field} <= {upper!r}",
            output_fields=[field, "vector"], timeout=5,
        )
        return sorted(((row[field] / scale, row["vector"]) for row in rows), key=lambda pair: pair[0])

    def _search(self, name, kind, metric, vectors, job_id, anchors, *, collect_probes=False):
        if kind == "isc21":
            encoder = self.isc21_encoder
            minimum, candidate = self.isc21_min_score, self.isc21_candidate_score
            fallback = max(0., candidate - SSCD_GEOMETRY_MAX_RELAXATION)
        else:
            encoder = self.encoder
            minimum, candidate, fallback = self.sscd_min_score, self.sscd_candidate_score, self.sscd_fallback_score
        if metric == "COSINE":
            params = {"ef": max(64, self.top_k)}
        else:
            params = {"nprobe": 16} if self.binary_type == "BIN_IVF_FLAT" else {}
        for batch in batches(vectors, 64):
            results = self.client.search(
                name, data=[vector for _, vector in batch], anns_field="vector",
                limit=self.top_k, filter="episode_id != " + json.dumps(job_id),
                output_fields=["episode_id"] + (
                    ["video_asset_id", "timestamp_ms"] if self.asset_locations else ["timestamp_s"]
                ),
                search_params={"metric_type": metric, "params": params},
                consistency_level="Strong", timeout=25,
            )
            for (timestamp, _), hits in zip(batch, results):
                for rank, hit in enumerate(hits):
                    distance = hit["distance"]
                    if collect_probes and rank < 2 and distance >= .22:
                        row = hit["entity"]
                        reference_s = row["timestamp_ms"] / 1000 if self.asset_locations else row["timestamp_s"]
                        anchors[row["episode_id"]][kind + "_probe"].append({
                            "query_s": timestamp, "reference_s": reference_s, "similarity": distance,
                        })
                    if metric == "COSINE" and distance < fallback:
                        continue
                    if metric == "HAMMING" and distance > MAX_DHASH_DISTANCE:
                        continue
                    row = hit["entity"]
                    anchor = {
                        "query_s": timestamp,
                        "reference_s": row["timestamp_ms"] / 1000 if self.asset_locations else row["timestamp_s"],
                        "distance": round(1 - max(-1, min(1, distance)), 4) if metric == "COSINE" else int(distance),
                        "mirrored": kind == "mirror",
                    }
                    if metric == "COSINE":
                        anchor["metric"] = "cosine_distance"
                        anchor["sample_stride"] = encoder.frame_stride
                    if self.asset_locations:
                        anchor["video_asset_id"] = row["video_asset_id"]
                    if metric == "COSINE" and candidate < minimum:
                        if distance < candidate:
                            anchor["geometry_fallback"] = True
                            anchors[row["episode_id"]][kind + "_fallback"].append(anchor)
                            continue
                        anchors[row["episode_id"]][kind + "_candidate"].append(anchor)
                        if distance < minimum:
                            continue
                    anchors[row["episode_id"]][kind].append(anchor)
