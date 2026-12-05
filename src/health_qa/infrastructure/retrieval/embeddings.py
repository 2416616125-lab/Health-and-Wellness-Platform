from pathlib import Path

from sentence_transformers import SentenceTransformer


class BgeM3Embedder:
    # 从指定本地路径加载向量模型。
    def __init__(self, model_path: Path):
        self.model = SentenceTransformer(str(model_path), local_files_only=True, device="cpu")

    # 批量编码原文或问题，返回与输入顺序相同的归一化向量列表。
    def encode(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, batch_size=8, normalize_embeddings=True).tolist()
