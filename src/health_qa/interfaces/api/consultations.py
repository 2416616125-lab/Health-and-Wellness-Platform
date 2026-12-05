import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import UUID4, BaseModel, ConfigDict, Field, StringConstraints

from health_qa.application.answers import QuestionAnswer
from health_qa.application.consultation_history import (
    ConfirmedChoice, ConsultationConflict, ConsultationNotFound, ConsultationSelection, SavedConsultation, SavedTurn,
)
from health_qa.application.consultation_memory import ConsultationContext, PreparedQuestion
from health_qa.application.consultation_trace import ConsultationTrace, trace_answer
from health_qa.infrastructure.operations import note_occurrence
from health_qa.interfaces.api.qa import (
    QuestionResponse, QuestionText, answer_legacy, answer_with_context, question_response, stream_response,
)
from health_qa.interfaces.consult.visitor import VisitorOwner, start_visitor
from health_qa.interfaces.workbench import NO_STORE


router = APIRouter(prefix="/api/v1/consult/sessions", tags=["咨询会话"])
logger = logging.getLogger(__name__)


class SavedQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: QuestionText


class SavedSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    turn_id: int = Field(gt=0)
    option: int = Field(ge=0)


class SessionTitleUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    custom_title: Annotated[str, StringConstraints(strip_whitespace=True, max_length=48)]


class SavedTurnResponse(QuestionResponse):
    question: str


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    comment: Annotated[str, StringConstraints(strip_whitespace=True, max_length=1000)] = ""


# 构造一个供咨询会话接口复用的 HTTP 404 异常。
def _not_found() -> HTTPException:
    return HTTPException(404, "找不到此咨询会话。", headers=NO_STORE)


# 按浏览器访客读取会话，返回各会话的 ID、标题和时间等列表信息。
@router.get("")
def list_sessions(request: Request, response: Response) -> tuple[SavedConsultation, ...]:
    response.headers.update(NO_STORE)
    return request.app.state.consultation_history.store.list(start_visitor(request, response))


# 为当前访客建立空会话，返回可用于后续发送问题的会话 ID 及元数据。
@router.post("", status_code=201)
def create_session(request: Request, response: Response) -> SavedConsultation:
    response.headers.update(NO_STORE)
    return request.app.state.consultation_history.store.create(start_visitor(request, response))


# 返回指定会话的问答列表，每条含问题、答复、引用及保存编号。会话不可访问时返回 404。
@router.get("/{session_id}", response_model_exclude_none=True)
def read_session(session_id: UUID4, owner: VisitorOwner, request: Request, response: Response) -> list[SavedTurnResponse]:
    response.headers.update(NO_STORE)
    try:
        turns = request.app.state.consultation_history.store.turns(owner, session_id)
    except ConsultationNotFound as error:
        raise _not_found() from error
    return [
        SavedTurnResponse(question=turn.question, **question_response(
            turn.answer, turn_id=turn.id, created_at=turn.created_at,
        ).model_dump())
        for turn in turns
    ]


# 把反馈关联到指定会话的某一轮答复，保存成功返回 204 空响应。
@router.post("/{session_id}/turns/{turn_id}/feedback", status_code=204)
def report_answer(session_id: UUID4, turn_id: int, body: FeedbackInput, owner: VisitorOwner, request: Request) -> Response:
    try:
        request.app.state.consultation_history.store.report_answer(owner, session_id, turn_id, body.comment)
    except ConsultationNotFound as error:
        raise _not_found() from error
    return Response(status_code=204, headers=NO_STORE)


# 设置会话自定义标题并返回更新后的会话。空标题恢复自动标题。
@router.patch("/{session_id}")
def rename_session(session_id: UUID4, body: SessionTitleUpdate, owner: VisitorOwner,
                   request: Request, response: Response) -> SavedConsultation:
    response.headers.update(NO_STORE)
    try:
        return request.app.state.consultation_history.store.rename(
            owner, session_id, body.custom_title or None,
        )
    except ConsultationNotFound as error:
        raise _not_found() from error


# 删除当前访客的指定会话并清理它的短期记忆，成功返回 204。
@router.delete("/{session_id}", status_code=204)
def delete_session(session_id: UUID4, owner: VisitorOwner, request: Request) -> Response:
    try:
        request.app.state.consultation_history.delete(owner, session_id)
    except ConsultationNotFound as error:
        raise _not_found() from error
    return Response(status_code=204, headers=NO_STORE)


# 接收新问题或候选选择。返回包括进度、正文片段和已保存消息编号的流式响应。
@router.post("/{session_id}/stream", response_class=StreamingResponse)
def ask_in_session(session_id: UUID4, body: SavedQuestion | SavedSelection, owner: VisitorOwner,
                   request: Request) -> StreamingResponse:
    state = request.app.state
    sessions = state.consultation_history
    # 普通问题必须属于当前访客的会话。点选候选项还要验证原回复和选项是否有效。
    try:
        if isinstance(body, SavedSelection):
            question = ConsultationSelection(body.turn_id, body.option)
            sessions.confirmed_choice(owner, session_id, question)
        else:
            sessions.store.turns(owner, session_id, limit=1)
            question = body.question
    except ConsultationNotFound as error:
        raise _not_found() from error
    except ConsultationConflict as error:
        raise HTTPException(409, str(error), headers=NO_STORE) from error

    # 把问答工作交给流式接口调度。progress 用于向浏览器报告模型和检索进度。
    # 用进度回调执行一轮保存式问答，返回含消息编号和时间的响应；会话冲突或已删除时返回不可用状态。
    def answer(progress) -> QuestionResponse:
        # 按会话上下文生成答复，返回答复与旧版流程可能给出的标准问题两项。
        def generate(prepared: PreparedQuestion, context: ConsultationContext, choice: ConfirmedChoice | None):
            text = prepared.question
            canonical = None

            # 执行模型或旧版问答并记录追踪信息，返回内部 QuestionAnswer。异常时生成可展示的失败状态。
            def execute(trace: ConsultationTrace) -> QuestionAnswer:
                nonlocal canonical
                try:
                    if not state.qa_agent_enabled:
                        result, canonical = answer_legacy(text, state, prepared)
                        return result
                    if choice is not None:
                        # 用户只点了一个名称。Agent 还需要原来的问题，才能继续查功效、厂商等字段。
                        result = answer_with_context(
                            state.consultation_agent, choice.agent_question(), context, progress=progress, trace=trace,
                            confirmed_choice=choice,
                        )
                        if result.status == "service_unavailable" and not (result.graph_sources or result.sources):
                            return QuestionAnswer(
                                "service_unavailable", f"已确认「{text}」。暂时无法生成答复，可以重新点选重试。",
                            )
                        return result

                    # 用当前问题和短期上下文调用 Agent，返回本轮正文、状态和证据。
                    def answer_question() -> QuestionAnswer:
                        return answer_with_context(
                            state.consultation_agent, text, context,
                            graph_lookup=getattr(state, "graph_lookup", None), progress=progress, trace=trace,
                        )

                    if context.cache_is_eligible(text):
                        return state.question_reuse.answer_agent(prepared.session_id, text, answer_question)
                    return answer_question()
                except Exception as error:
                    trace.record("execution", status="error", reason=type(error).__name__)
                    logger.warning("Saved consultation failed (%s)", type(error).__name__)
                    return QuestionAnswer("service_unavailable", "暂时无法获取答复，请稍后重试。")

            mode = "agent" if state.qa_agent_enabled else "legacy"
            result = trace_answer(mode, execute)
            return result, canonical

        # reply 组织历史上下文并保存本轮问答，随后把已保存的编号交给前端。
        try:
            turn = sessions.reply(owner, session_id, question, generate, agent_enabled=state.qa_agent_enabled)
        except ConsultationNotFound:
            return QuestionResponse(status="service_unavailable", answer="此咨询会话已删除。")
        except ConsultationConflict as error:
            return QuestionResponse(status="service_unavailable", answer=str(error))
        if turn.answer.status == "service_unavailable":
            note_occurrence(state.operations, "qa_unavailable")
        return question_response(turn.answer, turn_id=turn.id, created_at=turn.created_at)

    return stream_response(request, answer)
