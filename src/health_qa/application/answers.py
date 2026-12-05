from dataclasses import dataclass
from typing import Literal

from health_qa.domain.literature import PassageMatch
from health_qa.domain.product_names import ProductField, ProductKind


AnswerStatus = Literal["ok", "clarification_required", "insufficient_information", "consultation_boundary", "service_unavailable"]
AnswerOrigin = Literal["graph", "literature", "faq", "combined", "reference"]
ReviewStatus = Literal["verified", "partial", "unsupported", "unavailable"]
ProducerStatus = Literal["recorded", "candidate", "missing"]


@dataclass(frozen=True)
class GraphEvidence:
    id: str
    entity: str
    relation: str
    values: tuple[str, ...]
    total: int | None = None
    note: str | None = None
    producer_status: ProducerStatus | None = None


@dataclass(frozen=True)
class ConfirmationOption:
    name: str
    kind: ProductKind
    identifier: str = ""

    # 生成候选按钮的显示文字，有文号时在名称后附上文号。
    def label(self) -> str:
        return f"{self.name}（{self.identifier}）" if self.identifier else self.name


@dataclass(frozen=True)
class ConfirmationPrompt:
    question: str
    options: tuple[ConfirmationOption, ...]
    requested_field: ProductField = "other"


@dataclass(frozen=True)
class QuestionAnswer:
    status: AnswerStatus
    answer: str
    sources: list[PassageMatch] | None = None
    origin: AnswerOrigin | None = None
    graph_sources: list[GraphEvidence] | None = None
    cacheable: bool = False
    confirmation: ConfirmationPrompt | None = None
    degraded: bool = False
    review_status: ReviewStatus | None = None
    continuation_plan: dict[str, object] | None = None
