import asyncio
import json
import logging
from collections.abc import Callable, Iterator
from contextlib import suppress
from threading import Event
from typing import Annotated
from uuid import uuid5

from fastapi import APIRouter, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import UUID4, BaseModel, StringConstraints

from health_qa.application.agents.consultation_agent import invoke_consultation_agent
from health_qa.application.consultation_history import ConfirmedChoice
from health_qa.application.answers import (
    AnswerOrigin, AnswerStatus, ConfirmationPrompt, GraphEvidence, QuestionAnswer, ReviewStatus,
)
from health_qa.application.consultation_memory import ConsultationContext, PreparedQuestion
from health_qa.application.consultation_trace import ConsultationTrace, trace_answer
from health_qa.application.graph_qa import (
    MISSING_SYMPTOM_SCOPE, additional_symptom_mentions, reported_symptom_answer, symptom_query_answer,
)
from health_qa.application.intent import LEGACY_BOUNDARY_TEXTS, PERSONAL_BOUNDARY, requests_personal_care
from health_qa.domain.health_graph import HealthGraphLookup
from health_qa.infrastructure.operations import note_occurrence
from health_qa.interfaces.consult.visitor import start_visitor


router = APIRouter(prefix="/api/v1", tags=["问答"])
logger = logging.getLogger(__name__)
STREAM_HEARTBEAT_SECONDS = 10
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
LEGACY_REPLY_FOOTERS = {
    "图谱内容反映知识库记录，个人判断请由专业人员评估。",
    "部分内容因依据不足未列出。",
}


class QuestionRequest(BaseModel):
    question: QuestionText
    session_id: UUID4 | None = None


class LiteratureSource(BaseModel):
    source: str
    page: int | None
    text: str
    score: float | None = None
    fusion_score: float | None = None
    rerank_score: float | None = None
    url: str | None = None


class QuestionResponse(BaseModel):
    status: AnswerStatus
    answer: str
    sources: list[LiteratureSource] | None = None
    origin: AnswerOrigin | None = None
    graph_sources: list[GraphEvidence] | None = None
    confirmation: ConfirmationPrompt | None = None
    turn_id: int | None = None
    created_at: str | None = None
    review_status: ReviewStatus | None = None


def _scoped_question(body: QuestionRequest, request: Request, response: Response) -> QuestionRequest:
    if body.session_id is None:
        return body
    owner = start_visitor(request, response)
    return body.model_copy(update={"session_id": uuid5(body.session_id, owner)})


# 处理一次普通 HTTP 问答，返回正文、状态和证据。依赖不可用时使用 HTTP 503。
@router.post(
    "/qa",
    response_model_exclude_none=True,
    responses={503: {"model": QuestionResponse, "description": "知识库或文献检索不可用"}},
)
def ask(body: QuestionRequest, request: Request, response: Response) -> QuestionResponse:
    response.headers["Cache-Control"] = "no-store"
    result = _respond(_scoped_question(body, request, response), request)
    if result.status == "service_unavailable":
        response.status_code = 503
    return result


# 把一个事件名称及其字段编码成一行 JSON 字符串。
def _stream_event(event: str, **data) -> str:
    # NDJSON 每行是一个独立的 JSON 对象，浏览器读到换行就可以处理这条事件。
    return json.dumps({"event": event, **data}, ensure_ascii=False) + "\n"


# 沿着正文换行切分，每次产出最多 28 个字符作为流式正文片段。
def _answer_chunks(answer: str) -> Iterator[str]:
    for paragraph in answer.splitlines(keepends=True):
        for offset in range(0, len(paragraph), 28):
            yield paragraph[offset:offset + 28]


# 对给定问题返回 NDJSON 流。同一个请求可先收到进度，再收到正文和结果元数据。
@router.post("/qa/stream", response_class=StreamingResponse)
def ask_stream(body: QuestionRequest, request: Request, response: Response) -> StreamingResponse:
    question = _scoped_question(body, request, response)
    stream = stream_response(request, lambda progress: _respond(question, request, progress=progress))
    for cookie in response.headers.getlist("set-cookie"):
        stream.headers.append("set-cookie", cookie)
    return stream


# 把内部的进度回调和答复结果封装成 FastAPI 流式响应。
def stream_response(request: Request, answer: Callable[[Callable[[str], None]], QuestionResponse]) -> StreamingResponse:
    # 按产生顺序发送阶段、心跳、正文片段与完成事件。完成事件包含状态和证据。
    async def events():
        yield _stream_event("stage", stage="accepted")
        stages: asyncio.Queue[str | None] = asyncio.Queue()
        disconnected = Event()
        loop = asyncio.get_running_loop()

        # 把后台线程报告的进度安全放入事件循环的队列，无需返回值。
        def publish(stage: str) -> None:
            if not disconnected.is_set():
                loop.call_soon_threadsafe(stages.put_nowait, stage)

        # 调用实际问答函数取得结果。异常时记录运行故障并返回安全的不可用消息。
        def respond() -> QuestionResponse:
            try:
                return answer(publish)
            except Exception as error:
                logger.warning("Consultation stream failed (%s)", type(error).__name__)
                note_occurrence(getattr(request.app.state, "operations", None), "qa_unavailable")
                return QuestionResponse(status="service_unavailable", answer="暂时无法获取答复，请稍后重试。")

        # 问答在线程中执行，事件循环可以同时发送阶段更新和保活消息。
        worker = asyncio.create_task(run_in_threadpool(respond))
        worker.add_done_callback(lambda _: stages.put_nowait(None))
        try:
            while True:
                try:
                    stage = await asyncio.wait_for(stages.get(), STREAM_HEARTBEAT_SECONDS)
                except TimeoutError:
                    yield _stream_event("ping")
                    continue
                if stage is None:
                    break
                yield _stream_event("stage", stage=stage)
            result = worker.result()
            # 这里才发送正文。Agent 已结束查询、生成和适用的证据审核，所以首段接近完成时间。
            for chunk in _answer_chunks(result.answer):
                yield _stream_event("delta", text=chunk)
            yield _stream_event("done", **result.model_dump(exclude={"answer"}, exclude_none=True, mode="json"))
        finally:
            disconnected.set()
            with suppress(asyncio.CancelledError):
                await asyncio.shield(worker)

    return StreamingResponse(
        events(), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# 按配置选择 Agent 或旧版流程，转为统一 HTTP 响应。
def _respond(
    body: QuestionRequest, request: Request, *, progress: Callable[[str], None] | None = None,
) -> QuestionResponse:
    state = request.app.state
    agent_enabled = state.qa_agent_enabled
    if agent_enabled:
        result = trace_answer("agent", lambda trace: _ask_agent(body, state, trace, progress=progress))
    else:
        result = trace_answer("legacy", lambda _trace: _ask_legacy(body, state))

    if result.status == "service_unavailable":
        note_occurrence(getattr(state, "operations", None), "qa_unavailable")
    return question_response(result, include_origin=agent_enabled or body.session_id is not None)


# 把内部答案转换成对外字段，包括文字、状态、引用和可选的已保存轮次信息。
def question_response(result: QuestionAnswer, *, include_origin: bool = True, turn_id: int | None = None,
                      created_at: str | None = None) -> QuestionResponse:
    answer = result.answer
    status = result.status
    if status == "insufficient_information" and answer in LEGACY_BOUNDARY_TEXTS:
        status = PERSONAL_BOUNDARY.status
    if result.status == "ok":
        answer = "\n".join(line for line in answer.split("\n") if line.strip() not in LEGACY_REPLY_FOOTERS)
    sources = None
    if result.sources is not None:
        sources = [
            LiteratureSource(
                source=match.passage.source,
                page=match.passage.page,
                text=match.passage.text,
                score=match.score,
                fusion_score=match.fusion_score,
                rerank_score=match.rerank_score,
                url=match.passage.url,
            )
            for match in result.sources
        ]
    return QuestionResponse(
        status=status, answer=answer, sources=sources, graph_sources=result.graph_sources,
        origin=result.origin if include_origin else None, confirmation=result.confirmation, turn_id=turn_id, created_at=created_at,
        review_status=result.review_status,
    )


# 用问题和可选上下文运行 Agent；模型未配置时仍处理支持的边界和症状路径，返回内部答复。
def answer_with_context(
    workflow, question: str, context: ConsultationContext | None = None, *,
    graph_lookup: HealthGraphLookup | None = None, progress: Callable[[str], None] | None = None,
    trace: ConsultationTrace,
    confirmed_choice: ConfirmedChoice | None = None,
) -> QuestionAnswer:
    if workflow is None:
        if requests_personal_care(question):
            trace.record("route", decision="personal_care_boundary")
            return PERSONAL_BOUNDARY
        trace.record("route", decision="model_unconfigured")
        if added := additional_symptom_mentions(question):
            if not context or not context.symptom_filters:
                return MISSING_SYMPTOM_SCOPE
            candidates = {name: (name,) for name in (*context.symptom_filters, *added)}
            trace.record("symptom_followup", previous=len(context.symptom_filters), added=len(added))
            return symptom_query_answer(candidates, graph_lookup)
        if result := reported_symptom_answer(question, graph_lookup):
            trace.record("symptom_rewrite", decision="rule_fallback")
            trace.record("retrieval", tool="lookup_symptom_diseases", status=result.status)
            return result
        return QuestionAnswer(
            "service_unavailable", "咨询助手的模型服务暂未配置。",
        )
    trace.record("execution", path="workflow")
    # 两个流式入口最终都从这里启动同一套 LangGraph 工作流。
    return invoke_consultation_agent(
        workflow, question, context, progress=progress, trace=trace, confirmed_choice=confirmed_choice,
    )


# 执行 Agent 问答。有会话 ID 时读取并记录短期记忆，符合条件时复用缓存结果。
def _ask_agent(
    body: QuestionRequest, state, trace: ConsultationTrace, *, progress: Callable[[str], None] | None = None,
) -> QuestionAnswer:
    workflow = state.consultation_agent
    graph_lookup = getattr(state, "graph_lookup", None)
    if body.session_id is None:
        return answer_with_context(workflow, body.question, graph_lookup=graph_lookup, progress=progress, trace=trace)

    memory = state.consultation_memory
    prepared, context = memory.begin(body.session_id, body.question)

    # 在需要执行或重算时用当前问题和上下文调用工作流，返回新的内部答复。
    def execute() -> QuestionAnswer:
        return answer_with_context(workflow, body.question, context, graph_lookup=graph_lookup, progress=progress, trace=trace)

    result = (state.question_reuse.answer_agent(body.session_id, body.question, execute)
              if context.cache_is_eligible(body.question) else execute())
    memory.record_agent(prepared, result)
    return result


# 准备旧版问答上下文，调用旧版流程并在有会话时记录结果，返回内部答复。
def _ask_legacy(body: QuestionRequest, state) -> QuestionAnswer:
    memory = state.consultation_memory
    prepared = memory.prepare(body.session_id, body.question) if body.session_id is not None else None
    answer, canonical_question = answer_legacy(body.question, state, prepared)
    if prepared is not None:
        memory.record(prepared, answer, canonical_question)
    return answer


# 解析有效问法并调用旧版工作流，返回答复以及可用于记忆的标准图谱问题。
def answer_legacy(text: str, state, prepared: PreparedQuestion | None) -> tuple[QuestionAnswer, str | None]:
    if prepared is not None and prepared.clarification is not None:
        return prepared.clarification, None
    question = prepared.effective_question if prepared else text
    canonical_question = None

    # 调用旧版 LangGraph 查询，并同时捕获用于追问解析的标准问句。
    def execute() -> QuestionAnswer:
        nonlocal canonical_question
        result = state.qa_workflow.invoke({"question": question})
        canonical_question = result.get("graph_question")
        return result["answer"]

    cache_session = prepared.session_id if prepared is not None and question == text else None
    result = state.question_reuse.answer(cache_session, question, execute)
    return result, canonical_question
