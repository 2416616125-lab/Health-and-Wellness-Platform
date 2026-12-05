from health_qa.domain.literature import LiteratureIndex, Passage, PassageMatch, TextEmbedder


class LiteratureRetrieval:
    # 注入文本向量编码器和文献索引，供入库与检索共同使用。
    def __init__(self, embedder: TextEmbedder, index: LiteratureIndex):
        self.embedder = embedder
        self.index = index

    # 给原文生成向量并写入索引，返回写入的片段数。
    def index_passages(self, passages: list[Passage]) -> int:
        if not passages:
            raise ValueError("PDF 中未提取到可检索的文字。")
        vectors = self.embedder.encode([passage.text for passage in passages])
        self.index.upsert(passages, vectors)
        return len(passages)

    # 把问题转换为查询向量并查索引，返回相似片段及分数，可排除停用来源。
    def search(
        self, question: str, limit: int = 3, *, excluded_sources: tuple[str, ...] = (),
    ) -> list[PassageMatch]:
        question = question.strip()
        if not question or limit < 1:
            raise ValueError("请输入非空问题，检索条数至少为 1。")
        vector = self.embedder.encode([question])[0]
        if excluded_sources:
            return self.index.search(vector, limit, excluded_sources=excluded_sources)
        return self.index.search(vector, limit)
