import logging
from pathlib import Path
from threading import Lock

from health_qa.application.hybrid_retrieval import RerankUnavailable
from health_qa.domain.literature import Passage


logger = logging.getLogger(__name__)


class LocalCrossEncoder:
    # 保存重排模型路径，等待第一次请求时加载模型。
    def __init__(self, model_path: Path):
        self.model_path = model_path.resolve()
        self._lock = Lock()
        self._model = None
        self._last_status = "not_checked"

    # 根据模型路径和上次调用结果返回重排可用状态。
    @property
    def health_status(self) -> str:
        weights = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json", "pytorch_model.bin.index.json")
        if not (self.model_path / "config.json").is_file() or not any(
            (self.model_path / name).is_file() for name in weights
        ):
            return "unavailable"
        return self._last_status

    # 为每组问题和片段打相关度分，返回与传入片段顺序对应的分数列表。
    def score(self, question: str, passages: list[Passage]) -> list[float]:
        with self._lock:
            try:
                if self._model is None:
                    if not self.model_path.is_dir():
                        raise FileNotFoundError("Reranker model directory")
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(
                        str(self.model_path), device="cpu", local_files_only=True, max_length=512,
                    )
                pairs = [(question, passage.text) for passage in passages]
                scores = [float(score) for score in self._model.predict(pairs, batch_size=8, show_progress_bar=False)]
            except Exception as error:
                self._last_status = "unavailable"
                logger.warning("Local reranker failed (%s)", type(error).__name__)
                raise RerankUnavailable from error
            self._last_status = "ready"
            return scores
