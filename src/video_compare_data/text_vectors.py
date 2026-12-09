from __future__ import annotations

import hashlib
import json
import os
import re

from .vector_search import batches


class MilvusDialogueIndex:
    def __init__(self, uri: str, version: str, dimensions: int):
        prefix = os.getenv("MILVUS_COLLECTION_PREFIX", "video_compare")
        if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]{0,79}", prefix):
            raise ValueError("MILVUS_COLLECTION_PREFIX 应为不超过 80 字符的集合名前缀")
        digest = hashlib.sha256(version.encode()).hexdigest()[:16]
        self.name = f"{prefix}_bge_{digest}"
        self.uri = uri
        self.database = os.getenv("MILVUS_DB", "default")
        self.dimensions = dimensions
        self.client = None
        self.key = ""

    def initialize(self):
        if self.client is not None:
            return
        from pymilvus import DataType, MilvusClient

        client = MilvusClient(uri=self.uri, db_name=self.database, token=os.getenv("MILVUS_TOKEN", ""), timeout=8)
        try:
            if not client.has_collection(self.name, timeout=8):
                schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
                schema.add_field("segment_key", DataType.VARCHAR, is_primary=True, max_length=64)
                schema.add_field("episode_id", DataType.VARCHAR, max_length=64)
                schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.dimensions)
                indexes = client.prepare_index_params()
                indexes.add_index("vector", metric_type="COSINE", index_type="HNSW",
                                  params={"M": 16, "efConstruction": 128})
                client.create_collection(self.name, schema=schema, index_params=indexes,
                                         consistency_level="Strong", timeout=45)
            description = client.describe_collection(self.name, timeout=8)
            fields = {field["name"]: field for field in description["fields"]}
            vector = fields.get("vector", {})
            indexes = [client.describe_index(self.name, name, timeout=8)
                       for name in client.list_indexes(self.name, timeout=8)]
            if (fields.get("segment_key", {}).get("type") != DataType.VARCHAR
                    or not fields.get("segment_key", {}).get("is_primary")
                    or fields.get("episode_id", {}).get("type") != DataType.VARCHAR
                    or vector.get("type") != DataType.FLOAT_VECTOR
                    or int(vector.get("params", {}).get("dim", 0)) != self.dimensions
                    or not any(index.get("field_name") == "vector" and index.get("index_type") == "HNSW"
                               and index.get("metric_type") == "COSINE" for index in indexes)):
                raise ValueError(f"Milvus 对白向量集合 {self.name} 的字段或索引与配置不匹配")
            client.load_collection(self.name, timeout=45)
            identity = [self.uri, self.database, self.name, description["collection_id"]]
            self.key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        except Exception:
            client.close()
            raise
        self.client = client

    def replace(self, episode_id: str, keys: list[str], vectors) -> None:
        rows = ({"segment_key": key, "episode_id": episode_id, "vector": vector.tolist()}
                for key, vector in zip(keys, vectors, strict=True))
        for batch in batches(rows, 256):
            self.client.upsert(self.name, batch, timeout=25)

        # Verify the full destination before the caller retires any legacy vectors.
        remaining = set(keys)
        stale = []
        cursor = self.client.query_iterator(
            self.name, filter="episode_id == " + json.dumps(episode_id), output_fields=["segment_key"],
            consistency_level="Strong", batch_size=256, timeout=25,
        )
        try:
            while batch := cursor.next():
                for row in batch:
                    key = row["segment_key"]
                    if key in remaining:
                        remaining.remove(key)
                    else:
                        stale.append(key)
        finally:
            cursor.close()
        if remaining:
            raise RuntimeError(f"Milvus 中有 {len(remaining)} 段 BGE 向量尚未写入")
        for batch in batches(stale, 256):
            self.client.delete(self.name, ids=batch, timeout=25)

    def search(self, vectors, job_id: str, min_score: float):
        position = 0
        for batch in batches(vectors, 64):
            result = self.client.search(
                self.name, data=[vector.tolist() for vector in batch], anns_field="vector",
                filter="episode_id != " + json.dumps(job_id), output_fields=["segment_key", "episode_id"],
                limit=24, search_params={"metric_type": "COSINE", "params": {"ef": 64}},
                consistency_level="Strong", timeout=25,
            )
            if len(result) != len(batch):
                raise RuntimeError("Milvus 返回的 BGE 查询批次不完整")
            for number, hits in enumerate(result, start=position):
                for hit in hits:
                    score = hit["distance"]
                    if score >= min_score:
                        entity = hit["entity"]
                        yield number, entity["segment_key"], entity["episode_id"], min(1., score)
            position += len(batch)
