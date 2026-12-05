import json
from collections.abc import Iterator
from pathlib import Path

from pymilvus import DataType, MilvusClient

from health_qa.domain.literature import Passage, PassageMatch


class MilvusLiteratureIndex:
    collection = "literature_bge_m3"

    # 连接指定路径的本地 Milvus Lite 数据库。
    def __init__(self, database_path: Path):
        self.client = MilvusClient(str(database_path))

    # 关闭 Milvus Lite 客户端，无返回值。
    def close(self) -> None:
        self.client.close()

    # 按应用约定创建保存原文字段及向量的集合，无返回值。
    def _create_collection(self) -> None:
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=64)
        schema.add_field("source", DataType.VARCHAR, max_length=1024)
        schema.add_field("page", DataType.INT64)
        schema.add_field("text", DataType.VARCHAR, max_length=4096)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
        index = self.client.prepare_index_params()
        index.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
        self.client.create_collection(self.collection, schema=schema, index_params=index)

    # 将原文和对应向量写入集合，相同片段 ID 覆盖旧值。
    def upsert(self, passages: list[Passage], vectors: list[list[float]]) -> None:
        rows = [
            {"id": p.id, "source": p.source, "page": p.page, "text": p.text, "vector": vector}
            for p, vector in zip(passages, vectors, strict=True)
        ]
        if not self.client.has_collection(self.collection):
            self._create_collection()
        self.client.upsert(self.collection, data=rows)
        self.client.flush(self.collection)

    # 批量核对片段 ID，返回数据库已经收录的 ID 集合。
    def existing_ids(self, passage_ids: list[str]) -> set[str]:
        if not passage_ids or not self.client.has_collection(self.collection):
            return set()
        self.client.load_collection(self.collection)
        indexed = set()
        for start in range(0, len(passage_ids), 256):
            rows = self.client.get(self.collection, ids=passage_ids[start:start + 256], output_fields=["id"])
            indexed.update(row["id"] for row in rows)
        return indexed

    # 逐批读取数据库中的片段元数据和原文，逐条产生 Passage 对象。
    def iter_passages(self) -> Iterator[Passage]:
        if not self.client.has_collection(self.collection):
            return
        self.client.load_collection(self.collection)
        iterator = self.client.query_iterator(
            self.collection, batch_size=256, output_fields=["id", "source", "page", "text"],
        )
        try:
            while batch := iterator.next():
                for row in batch:
                    yield Passage(row["id"], row["source"], row["page"], row["text"])
        finally:
            iterator.close()

    # 以查询向量查相似片段，返回原文、页码及分数；可按来源排除。
    def search(
        self, vector: list[float], limit: int, *, excluded_sources: tuple[str, ...] = (),
    ) -> list[PassageMatch]:
        if not self.client.has_collection(self.collection):
            return []
        self.client.load_collection(self.collection)
        hits = self.client.search(
            self.collection,
            data=[vector],
            filter=f"source not in {json.dumps(excluded_sources, ensure_ascii=False)}" if excluded_sources else "",
            limit=limit,
            search_params={"metric_type": "COSINE"},
            output_fields=["source", "page", "text"],
        )[0]
        return [
            PassageMatch(
                Passage(hit["id"], hit["entity"]["source"], hit["entity"]["page"], hit["entity"]["text"]),
                hit["distance"],
            )
            for hit in hits if hit["entity"]["source"] not in excluded_sources
        ]
