from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import Protocol
from uuid import UUID, uuid5

from health_qa.application.answers import ConfirmationOption, QuestionAnswer
from health_qa.application.consultation_memory import ConsultationContext, ConsultationMemory, PreparedQuestion
from health_qa.domain.product_names import ProductField


@dataclass(frozen=True)
class SavedConsultation:
    id: UUID
    title: str
    updated_at: str
    custom_title: str | None = None


@dataclass(frozen=True)
class SavedTurn:
    id: int
    question: str
    answer: QuestionAnswer
    created_at: str | None = None


@dataclass(frozen=True)
class AnswerFeedback:
    id: int
    reporter: str
    question: str
    answer: str
    comment: str
    created_at: str


@dataclass(frozen=True)
class ConsultationSelection:
    turn_id: int
    option: int


@dataclass(frozen=True)
class ConfirmedChoice:
    question: str
    option: ConfirmationOption
    requested_field: ProductField
    continuation_plan: dict[str, object] | None = None

    # 把已选候选、完整显示名称和原问题合成一条 Agent 输入。
    def agent_question(self) -> str:
        return f"已通过候选按钮确认查询对象为「{self.option.label()}」。\n原问题：{self.question}"

class ConsultationNotFound(RuntimeError):
    pass


class ConsultationConflict(RuntimeError):
    pass


class ConsultationStore(Protocol):
    # 约定按账号返回已保存会话的摘要元组。
    def list(self, owner: str) -> tuple[SavedConsultation, ...]: ...

    # 约定为账号创建空会话并返回其摘要。
    def create(self, owner: str) -> SavedConsultation: ...

    # 约定修改指定会话标题并返回新摘要。传 None 清空自定义标题。
    def rename(self, owner: str, session_id: UUID, custom_title: str | None) -> SavedConsultation: ...

    # 约定按账号读取会话问答，可限制条数并过滤失败回复。
    def turns(
        self, owner: str, session_id: UUID, *, limit: int | None = None, include_unavailable: bool = True,
    ) -> tuple[SavedTurn, ...]: ...

    # 约定保存一轮问题及答复，返回带编号和时间的记录。
    def append(self, owner: str, session_id: UUID, question: str, answer: QuestionAnswer) -> SavedTurn: ...

    # 约定保存对指定历史答复的反馈，只写入数据。
    def report_answer(self, owner: str, session_id: UUID, turn_id: int, comment: str) -> None: ...

    # 约定返回答复反馈记录，可用 before 指定分页位置。
    def feedback(self, before: int | None = None) -> tuple[AnswerFeedback, ...]: ...

    # 约定删除账号下的指定会话，无返回值。
    def delete(self, owner: str, session_id: UUID) -> None: ...


class ConsultationHistory:
    # 注入问答存储和短期记忆，初始化用于限制同一会话并发的状态。
    def __init__(self, store: ConsultationStore, memory: ConsultationMemory):
        self.store = store
        self.memory = memory
        self._active: set[tuple[str, UUID]] = set()
        self._lock = Lock()

    # 删除持久化会话并清理对应短期记忆，无返回值。
    def delete(self, owner: str, session_id: UUID) -> None:
        with self._lock:
            self.store.delete(owner, session_id)
        self.memory.discard(self._memory_id(owner, session_id))

    # 用账号和会话 ID 推导存储短期上下文用的 UUID。
    @staticmethod
    def _memory_id(owner: str, session_id: UUID) -> UUID:
        # 用账号和会话 ID 生成稳定的短期记忆标识，把不同账号的上下文隔开。
        return uuid5(uuid5(session_id, owner), "saved-consultation")

    # 准备会话上下文，生成并保存本轮答复，返回保存后的问答。并发提交同一会话时报告冲突。
    def reply(
        self, owner: str, session_id: UUID, question: str | ConsultationSelection,
        generate: Callable[[PreparedQuestion, ConsultationContext, ConfirmedChoice | None], tuple[QuestionAnswer, str | None]],
        *, agent_enabled: bool,
    ) -> SavedTurn:
        key = (owner, session_id)
        # 同一会话一次只处理一个问题，避免两个请求交叉读取或写入问答顺序。
        with self._lock:
            if key in self._active:
                raise ConsultationConflict("此会话正在生成答复，请稍后重试。")
            self._active.add(key)
        try:
            choice = None
            if isinstance(question, ConsultationSelection):
                choice = self.confirmed_choice(owner, session_id, question)
                question = choice.option.label()
            else:
                self.store.turns(owner, session_id, limit=0)
            memory_id = self._memory_id(owner, session_id)
            if agent_enabled:
                prepared, context = self.memory.begin(memory_id, question)
            else:
                prepared, context = self.memory.prepare(memory_id, question), ConsultationContext()
            answer, canonical = generate(prepared, context, choice)
            # 先保存工作台可回看的问答，再更新后续追问要用的短期上下文。
            with self._lock:
                turn = self.store.append(owner, session_id, question, answer)
            if agent_enabled:
                self.memory.record_agent(prepared, answer)
            else:
                self.memory.record(prepared, answer, canonical)
            return turn
        finally:
            with self._lock:
                self._active.remove(key)

    # 核对当前有效答复及按钮下标，返回包含原问题和选中对象的记录。
    def confirmed_choice(self, owner: str, session_id: UUID, selection: ConsultationSelection) -> ConfirmedChoice:
        history = self.store.turns(owner, session_id, limit=1, include_unavailable=False)
        if history and history[-1].id == selection.turn_id:
            turn = history[-1]
            confirmation = turn.answer.confirmation
            if confirmation is not None and 0 <= selection.option < len(confirmation.options):
                return ConfirmedChoice(
                    turn.question, confirmation.options[selection.option], confirmation.requested_field,
                    turn.answer.continuation_plan,
                )
        raise ConsultationConflict("该组选项已失效，请以当前会话的最新答复为准。")
