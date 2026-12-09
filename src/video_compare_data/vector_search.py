from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from .sscd import SSCDEncoder


MAX_DHASH_DISTANCE = 9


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
        if not 1 <= self.top_k <= 512 or not 0 < self.sscd_min_score <= 1:
            raise ValueError("MILVUS_TOP_K 应在 1～512 之间，SSCD_MIN_SCORE 应在 (0, 1] 内")
        self.model_path = os.getenv("SSCD_MODEL")
        self.client = None
        self.encoder = None
        self.sscd_name = None
        self.key = ""

    @classmethod
    def from_env(cls, jobs_dir: Path, *, asset_locations: bool = False):
        uri = os.getenv("MILVUS_URI")
        if os.getenv("SSCD_MODEL") and not uri:
            raise ValueError("配置 SSCD_MODEL 时需同时配置 MILVUS_URI")
        if not uri:
            return None
        index = cls(uri, jobs_dir)
        index.asset_locations = asset_locations
        if asset_locations:
            index.binary_name += "_asset"
        return index

    def initialize(self) -> bool:
        if self.client is not None:
            return False
        from pymilvus import DataType, MilvusClient

        if self.model_path and self.encoder is None:
            self.encoder = SSCDEncoder(Path(self.model_path))
            self.sscd_name = self.prefix + "_sscd_" + self.encoder.version
            if self.asset_locations:
                self.sscd_name += "_asset"
        client = MilvusClient(
            uri=self.uri, token=os.getenv("MILVUS_TOKEN", ""),
            db_name=os.getenv("MILVUS_DB", "default"), timeout=8,
        )
        created = False
        collections = [(self.binary_name, DataType.BINARY_VECTOR, 64, "HAMMING", self.binary_type)]
        if self.sscd_name:
            collections.append((self.sscd_name, DataType.FLOAT_VECTOR, 512, "COSINE", "HNSW"))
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
                    created = True
                self._validate_collection(client, name, vector_type, dimensions, index_type, self.asset_locations)
                client.load_collection(name, timeout=45)
        except Exception:
            client.close()
            raise
        self.key = hashlib.sha256(
            json.dumps([self.uri, os.getenv("MILVUS_DB", "default"), self.binary_name, self.sscd_name]).encode()
        ).hexdigest()
        self.client = client
        return created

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
        frames = payload["frames"]
        binary = ((frame["timestamp_s"], value) for frame, value in fingerprint_values(frames, "dhash64"))
        self._upsert(self.binary_name, episode_id, binary, asset_id)
        if self.encoder is not None:
            media = {"resolve_source": self.resolve_source} if self.resolve_source else {}
            vectors = self.encoder.encode(self.jobs_dir / episode_id, filename, frames, payload["fps"], **media)
            self._upsert(self.sscd_name, episode_id, vectors, asset_id)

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

        for batch in batches(rows(), 256):
            self.client.upsert(name, batch, timeout=25)

    def find(self, job_id: str, filename: str, payload: dict):
        anchors = defaultdict(lambda: defaultdict(list))
        frames = payload["frames"]
        for field, kind in [("dhash64", "visual"), ("mirror_dhash64", "mirror")]:
            vectors = ((frame["timestamp_s"], value) for frame, value in fingerprint_values(frames, field))
            self._search(self.binary_name, kind, "HAMMING", vectors, job_id, anchors)
        if self.encoder is not None:
            media = {"resolve_source": self.resolve_source} if self.resolve_source else {}
            vectors = self.encoder.encode(self.jobs_dir / job_id, filename, frames, payload["fps"], query=True, **media)
            self._search(self.sscd_name, "sscd", "COSINE", vectors, job_id, anchors)
        return anchors

    def _search(self, name, kind, metric, vectors, job_id, anchors):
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
                for hit in hits:
                    distance = hit["distance"]
                    if metric == "COSINE" and distance < self.sscd_min_score:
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
                    if self.asset_locations:
                        anchor["video_asset_id"] = row["video_asset_id"]
                    anchors[row["episode_id"]][kind].append(anchor)
