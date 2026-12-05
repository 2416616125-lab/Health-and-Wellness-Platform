import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Protocol
from uuid import UUID, uuid4

from health_qa.application.answers import QuestionAnswer
from health_qa.application.graph_qa import (
    SYMPTOM_INTERSECTION_RELATION, additional_symptom_mentions, graph_question_target, verified_symptom_scope,
)
from health_qa.application.intent import direct_answer, social_reply
from health_qa.application.qa import split_combined_question, split_dependent_question


IDLE_SECONDS = 3 * 24 * 60 * 60
RECENT_TURNS = 12
SUMMARY_LIMIT = 1000
TEXT_LIMIT = 12000
logger = logging.getLogger(__name__)
FOLLOW_UP_PREFIX = re.compile(r"^(?:(?:那么|那|这个病|这种病|该病|这项检查|这款药|这种食物|它们|它)[，,：:\s]*)+")
FOLLOW_UP_INTENT = re.compile(
    r"^(?:(?:怎么|如何|怎样)(?:预防|治)|(?:有)?(?:什么|哪些)(?:症状|表现|检查|并发症|预防措施)"
    r"|需要(?:做|治疗)|治疗(?:周期|时间)|病因|治愈率|易感人群|应该避免|适合吃|挂什么科)"
)
SINGULAR_FOLLOW_UP = re.compile(
    r"^(?:(?:那么|那)[，,：:\s]*)?(?:其中(?:的)?[，,：:\s]*)?"
    r"(?:它(?!们)|这个病|这种病|该病)(?:的)?[，,：:\s]*"
)
MULTIPLE_SUBJECTS = re.compile(r"和|以及|或者|或|、|与|及|合并")
Topic = tuple[str, str]
UNKNOWN_TOPIC: Topic = ("unknown", "")
AMBIGUOUS_TOPIC: Topic = ("ambiguous", "")


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str
    topic: Topic | None
    unresolved: bool
    sources: tuple[str, ...]
    cacheable: bool = False
    symptom_update: tuple[str, ...] | None = None

    # 返回用来限制上下文的本轮字符数估计，包括问答、主题和来源。
    def size(self) -> int:
        return len(self.question) + len(self.answer) + sum(map(len, self.sources)) + (
            sum(map(len, self.topic)) if self.topic else 0
        )


@dataclass
class Summary:
    topic: Topic | None = None
    pending: str = ""
    sources: tuple[str, ...] = ()

    # 将旧问答的主题、待澄清信息和来源整理进摘要，直接更新摘要对象。
    def absorb(self, turn: Turn) -> None:
        if turn.topic is not None and turn.topic != self.topic:
            self.topic = turn.topic
            self.pending = ""
            self.sources = ()
        if turn.unresolved:
            topic_size = sum(map(len, self.topic)) if self.topic else 0
            self.pending = turn.question[:min(120, SUMMARY_LIMIT - topic_size)]
        elif turn.question == self.pending:
            self.pending = ""
        budget = SUMMARY_LIMIT - self.size_without_sources()
        kept = []
        for source in dict.fromkeys((*turn.sources, *self.sources)):
            if len(source) <= budget:
                kept.append(source)
                budget -= len(source)
        self.sources = tuple(kept)

    # 返回摘要里主题和待澄清信息的字符数。
    def size_without_sources(self) -> int:
        return len(self.pending) + (sum(map(len, self.topic)) if self.topic else 0)

    # 返回主题、待澄清信息和来源合计的字符数。
    def size(self) -> int:
        return self.size_without_sources() + sum(map(len, self.sources))


@dataclass
class Session:
    generation: str = field(default_factory=lambda: uuid4().hex)
    summary: Summary = field(default_factory=Summary)
    recent: list[Turn] = field(default_factory=list)
    next_sequence: int = 0
    last_recorded: int = 0
    symptom_filters: tuple[str, ...] = ()

    # 将一轮问答写入近期列表，并根据预算归并较旧的问答或更新症状筛选条件。
    def append(self, turn: Turn) -> None:
        if turn.symptom_update is not None:
            self.symptom_filters = turn.symptom_update
        self.recent.append(turn)
        # 最近几轮保留原问答。超过轮数或文本上限时，把最早一轮的关键信息并入摘要。
        while len(self.recent) > RECENT_TURNS or self.summary.size() + sum(t.size() for t in self.recent) > TEXT_LIMIT:
            self.summary.absorb(self.recent.pop(0))

    # 从可变的会话状态构造一份供本轮使用的上下文快照。
    def context(self) -> "ConsultationContext":
        return ConsultationContext(
            self.summary.topic, self.summary.pending, self.summary.sources, tuple(self.recent), self.symptom_filters,
        )


@dataclass(frozen=True)
class PreparedQuestion:
    session_id: UUID
    generation: str | None
    sequence: int
    question: str
    effective_question: str
    clarification: QuestionAnswer | None = None


@dataclass(frozen=True)
class ConsultationContext:
    topic: Topic | None = None
    pending: str = ""
    sources: tuple[str, ...] = ()
    recent: tuple[Turn, ...] = ()
    symptom_filters: tuple[str, ...] = ()

    # 优先返回最近有主题的问答主题，没有时从摘要取主题。
    def latest_topic(self) -> Topic | None:
        return next((turn.topic for turn in reversed(self.recent) if turn.topic is not None), self.topic)

    # 判断单数指代是否承接了有多个对象的历史主题，需要明确时返回 True。
    def needs_topic_clarification(self, question: str) -> bool:
        topic = self.latest_topic()
        if topic is None or topic[0] != "ambiguous":
            return False
        prefix = SINGULAR_FOLLOW_UP.match(question)
        if prefix is None:
            return False
        tail = question[prefix.end():].rstrip(" 。！!？?呢").removesuffix("是什么")
        return not tail or FOLLOW_UP_INTENT.fullmatch(tail) is not None

    # 判断当前问题能否复用答案。近期存在上下文时要求上一轮问题相同且允许缓存。
    def cache_is_eligible(self, question: str) -> bool:
        if self.recent:
            latest = self.recent[-1]
            return latest.cacheable and latest.question == question
        return not (self.topic or self.pending or self.sources)


class ConsultationMemoryUnavailable(RuntimeError):
    pass


class ConsultationMemoryStore(Protocol):
    # 约定原子更新短期记忆，返回已保存的会话状态或表示无需写入的 None。
    def update(self, session_id: UUID, change: Callable[[Session | None], Session | None]) -> Session | None:
        """Apply `change` atomically to the current session or `None` if absent.

        The store may rerun the callback after a conflicting write. A callback
        result of `None` leaves the stored session and expiry untouched. A
        session result is saved with a refreshed expiry.
        The method returns the saved session or `None` for no write.
        """

    # 约定清理指定会话的短期记忆，无返回值。
    def discard(self, session_id: UUID) -> None: ...

    # 约定报告会话存储的可用状态字符串。
    @property
    def health_status(self) -> str: ...


class ConsultationMemory:
    # 保存注入的记忆存储，供读取、更新和清理会话使用。
    def __init__(self, store: ConsultationMemoryStore):
        self._store = store

    # 直接返回底层短期记忆存储报告的状态。
    @property
    def health_status(self) -> str:
        return self._store.health_status

    # 尝试删除短期记忆，存储故障时写告警日志，无返回值。
    def discard(self, session_id: UUID) -> None:
        try:
            self._store.discard(session_id)
        except ConsultationMemoryUnavailable:
            logger.warning("Consultation memory deletion unavailable")

    # 为旧版追问解析指代，返回原问题、有效问句及可能的澄清答复。
    def prepare(self, session_id: UUID, question: str) -> PreparedQuestion:
        prepared, context = self.begin(session_id, question)
        topic = context.latest_topic()
        prefix = FOLLOW_UP_PREFIX.match(question)
        if direct_answer(question) is not None or (prefix is None and not FOLLOW_UP_INTENT.match(question)):
            return prepared
        tail = question[prefix.end():] if prefix else question
        explicit = graph_question_target(tail)
        if explicit and (
            not FOLLOW_UP_INTENT.match(tail) or tail.rstrip(" 。！!？?呢").endswith(explicit[1])
        ):
            return replace(prepared, effective_question=tail)
        if topic and topic not in {AMBIGUOUS_TOPIC, UNKNOWN_TOPIC}:
            effective_question = topic[1] + tail
            if graph_question_target(effective_question) == topic:
                return replace(prepared, effective_question=effective_question)
        return replace(
            prepared,
            clarification=QuestionAnswer("insufficient_information", "请明确这次想继续了解哪个健康问题，例如「高血压怎么预防？」"),
        )

    # 为提问创建或读取会话快照，返回本轮标识和上下文。短期存储不可用时使用空上下文。
    def begin(self, session_id: UUID, question: str) -> tuple[PreparedQuestion, ConsultationContext]:
        # 分配本轮序号，并取出同一会话的短期上下文。
        # 缺少存储记录时创建新状态，为本轮递增序号并返回更新后的会话。
        def start(session: Session | None) -> Session:
            if session is None:
                session = Session()
            session.next_sequence += 1
            return session

        try:
            session = self._store.update(session_id, start)
        except ConsultationMemoryUnavailable:
            logger.warning("Consultation memory read unavailable")
            session = None
        if session is None:
            return PreparedQuestion(session_id, None, 0, question, question), ConsultationContext()
        return PreparedQuestion(session_id, session.generation, session.next_sequence, question, question), session.context()

    # 把旧版问答与解析出的主题写入短期记忆，无返回值。
    def record(self, prepared: PreparedQuestion, answer: QuestionAnswer, canonical_question: str | None = None) -> None:
        topic = self._topic_for(prepared, canonical_question)
        self._record(prepared, _turn(prepared.question, answer, topic))

    # 把有效 Agent 答复转成短期记忆，略过服务失败状态，无返回值。
    def record_agent(self, prepared: PreparedQuestion, answer: QuestionAnswer) -> None:
        if answer.status == "service_unavailable":
            return
        self._record(prepared, _agent_turn(prepared.question, answer))

    # 尝试原子保存结构化问答；过期、乱序或存储失败时跳过写入。
    def _record(self, prepared: PreparedQuestion, turn: Turn) -> None:
        if prepared.generation is None:
            return

        # 只有会话代号及序号仍然有效时才追加问答。返回更新后的会话或 None。
        def append(session: Session | None) -> Session | None:
            # generation 区分旧会话状态和过期后重建的状态。序号防止迟到的答复覆盖新上下文。
            if session is None or session.generation != prepared.generation or prepared.sequence <= session.last_recorded:
                return None
            session.last_recorded = prepared.sequence
            session.append(turn)
            return session

        try:
            self._store.update(prepared.session_id, append)
        except ConsultationMemoryUnavailable:
            logger.warning("Consultation memory write unavailable")

    # 根据标准问句和已识别的原问属性确定主题，返回类型与名称或无主题标记。
    @staticmethod
    def _topic_for(prepared: PreparedQuestion, canonical_question: str | None) -> Topic | None:
        if prepared.clarification is not None or direct_answer(prepared.question) is not None:
            return None
        question = canonical_question or prepared.effective_question
        combined = split_combined_question(question)
        dependent = split_dependent_question(question)
        if dependent:
            return ("symptom", dependent[0])
        topic = graph_question_target(combined[0] if combined else question)
        if topic and MULTIPLE_SUBJECTS.search(topic[1]):
            return AMBIGUOUS_TOPIC
        return topic or UNKNOWN_TOPIC

# 把问答、主题和有限引用压缩成短期记忆使用的一轮记录。
def _turn(question: str, answer: QuestionAnswer, topic: Topic | None, graph_refs: tuple[str, ...] = ()) -> Turn:
    references = tuple(
        item.passage.source if item.passage.page is None else f"{item.passage.source} · PDF 第 {item.passage.page} 页"
        for item in answer.sources or ()
    )
    return Turn(question, answer.answer, topic, answer.status != "ok", (*graph_refs, *references), answer.cacheable)


# 计算本轮可保存的已核对症状筛选范围。无需变更时返回 None。
def symptom_scope_update(question: str, answer: QuestionAnswer) -> tuple[str, ...] | None:
    scope = verified_symptom_scope(answer)
    if social_reply(question) is not None or (additional_symptom_mentions(question) and len(scope) < 2):
        return None
    return scope


# 从 Agent 答复和图谱来源推断主题，并返回含症状筛选更新的记忆记录。
def _agent_turn(question: str, answer: QuestionAnswer) -> Turn:
    entities = {item.entity for item in answer.graph_sources or ()
                if item.relation != SYMPTOM_INTERSECTION_RELATION and (item.values or item.total)}
    topic = None
    if answer.status == "ok":
        if len(entities) == 1:
            topic = ("graph", next(iter(entities)))
        elif len(entities) > 1:
            topic = ("ambiguous", "、".join(sorted(entities))[:160])
        elif answer.sources:
            topic = ("question", question[:160])
    graph_refs = tuple(f"{item.entity} · {item.relation}" for item in answer.graph_sources or ())
    return replace(_turn(question, answer, topic, graph_refs), symptom_update=symptom_scope_update(question, answer))
