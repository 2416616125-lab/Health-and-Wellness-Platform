import logging
import re
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from threading import Lock
from time import monotonic
from uuid import UUID

from health_qa.application.answers import QuestionAnswer
from health_qa.application.graph_qa import is_graph_question


logger = logging.getLogger(__name__)
PERSONAL_CUES = re.compile(r"我|本人|家属|爸爸|妈妈|孩子|宝宝|患者是|身份证|手机号")
CacheKey = tuple[UUID, str]


class QuestionReuse:
    # 初始化按会话隔离的短时答案缓存，配置容量与过期时间，并维护正在计算的请求。
    def __init__(self, ttl_seconds: float = 60, capacity: int = 256):
        self._ttl_seconds = ttl_seconds
        self._capacity = capacity
        self._lock = Lock()
        self._answers: OrderedDict[CacheKey, tuple[float, QuestionAnswer]] = OrderedDict()
        self._in_flight: dict[CacheKey, Future[QuestionAnswer]] = {}
        self.health_status = "ready"

    # 处理旧版答复复用；有会话时仅缓存符合条件的成功图谱结果，返回最终答复。
    def answer(
        self, session_id: UUID | None, question: str, execute: Callable[[], QuestionAnswer]
    ) -> QuestionAnswer:
        if session_id is None or PERSONAL_CUES.search(question) or not is_graph_question(question):
            return execute()
        return self._reuse(
            (session_id, question), execute, lambda result: result.status == "ok" and result.sources is None,
        )

    # 对 Agent 的可缓存问题复用同会话结果，返回缓存或新生成的答复。
    def answer_agent(
        self, session_id: UUID, question: str, execute: Callable[[], QuestionAnswer],
    ) -> QuestionAnswer:
        if PERSONAL_CUES.search(question):
            return execute()
        return self._reuse((session_id, question), execute, lambda result: result.cacheable)

    # 按键查缓存并合并同一时间的重复请求，返回共享或实际执行的新答复。
    def _reuse(
        self, key: CacheKey, execute: Callable[[], QuestionAnswer], cacheable: Callable[[QuestionAnswer], bool],
    ) -> QuestionAnswer:
        pending = None
        owner = False
        with self._lock:
            try:
                cached = self._lookup(key)
                self.health_status = "ready"
            except Exception as error:
                self._report_fault(error)
            else:
                if cached is not None:
                    return cached
                pending = self._in_flight.get(key)
                owner = pending is None
                if pending is None:
                    pending = Future()
                    self._in_flight[key] = pending

        if pending is None:
            return execute()
        if not owner:
            return pending.result()

        try:
            result = execute()
        except BaseException as error:
            with self._lock:
                del self._in_flight[key]
            pending.set_exception(error)
            raise

        with self._lock:
            try:
                if cacheable(result):
                    self._store(key, result)
            except Exception as error:
                self._report_fault(error)
            finally:
                del self._in_flight[key]
        pending.set_result(result)
        return result

    # 按键查未过期的答复，同时维护访问顺序；没有可复用结果时返回 None。
    def _lookup(self, key: CacheKey) -> QuestionAnswer | None:
        entry = self._answers.get(key)
        if entry is None:
            return None
        expires_at, answer = entry
        if expires_at <= monotonic():
            del self._answers[key]
            return None
        self._answers.move_to_end(key)
        return answer

    # 按键保存答复及过期时间，超出容量时清理较早访问的项。
    def _store(self, key: CacheKey, answer: QuestionAnswer) -> None:
        now = monotonic()
        expired = [item for item, (expires_at, _) in self._answers.items() if expires_at <= now]
        for item in expired:
            del self._answers[item]
        self._answers[key] = (now + self._ttl_seconds, answer)
        self._answers.move_to_end(key)
        if len(self._answers) > self._capacity:
            self._answers.popitem(last=False)

    # 记录缓存异常以便排查，无返回值。
    def _report_fault(self, error: Exception) -> None:
        self.health_status = "degraded"
        logger.warning("Question reuse bypassed (%s)", type(error).__name__)
