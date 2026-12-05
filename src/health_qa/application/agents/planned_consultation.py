import re
from collections.abc import Callable
from dataclasses import replace
from time import monotonic

from health_qa.application.agents.retrieval_routing import AnswerStep
from health_qa.application.answers import AnswerStatus, GraphEvidence, QuestionAnswer
from health_qa.application.consultation_trace import ConsultationTrace
from health_qa.domain.literature import PassageMatch


CITATION = re.compile(r"\[(G?\d+)\]")
STATUS_PRIORITY: tuple[AnswerStatus, ...] = (
    "service_unavailable", "consultation_boundary", "clarification_required", "insufficient_information", "ok",
)


# 用共同的时间及调用预算执行独立子问，返回合并答复。
def execute_consultation_steps(
    steps: tuple[AnswerStep, ...],
    answer_question: Callable[[AnswerStep, int], tuple[QuestionAnswer, int]],
    trace: ConsultationTrace,
    *, deadline: float, max_tool_calls: int, initial_tool_calls: int = 0,
) -> QuestionAnswer:
    results: list[tuple[AnswerStep, QuestionAnswer]] = []
    tool_calls = initial_tool_calls
    # 独立子问按原顺序执行，累计工具调用次数，并一起使用父请求的截止时间。
    for step in steps:
        if monotonic() >= deadline or tool_calls >= max_tool_calls:
            answer = QuestionAnswer("service_unavailable", "已达到本次查询上限，请单独提交这个子问题。", degraded=True)
        else:
            answer, tool_calls = answer_question(step, tool_calls)
        trace.record("plan_step", step=step.id, operation="answer", status=answer.status, tool_calls=tool_calls)
        results.append((step, answer))
    return _merge_step_answers(results)


# 重编图谱和原文引用后拼接各子问，返回整体状态及合并的证据。
def _merge_step_answers(results: list[tuple[AnswerStep, QuestionAnswer]]) -> QuestionAnswer:
    graph: list[GraphEvidence] = []
    sources: list[PassageMatch] = []
    sections = []
    for step, answer in results:
        # 子问各自可能有 G1 和 [1]。合并时同步改正文和证据编号，让每个引用指向正确的出处。
        ids = {str(index): str(len(sources) + index) for index, _ in enumerate(answer.sources or (), 1)}
        sources.extend(answer.sources or ())
        for record in answer.graph_sources or ():
            index = f"G{len(graph) + 1}"
            ids[record.id] = index
            graph.append(replace(record, id=index))
        body = CITATION.sub(lambda match: f"[{ids[match[1]]}]" if match[1] in ids else "", answer.answer)
        sections.append(f"{step.id}. {CITATION.sub('', step.question)}\n{body}")
    statuses = {answer.status for _, answer in results}
    status = next(value for value in STATUS_PRIORITY if value in statuses)
    if status == "service_unavailable" and "ok" in statuses:
        status = "insufficient_information"
    reviews = {answer.review_status for _, answer in results if answer.review_status}
    if "ok" in statuses and reviews & {"unsupported", "unavailable"}:
        review_status = "partial"
    elif "unavailable" in reviews:
        review_status = "unavailable"
    elif len(reviews) > 1 or "partial" in reviews:
        review_status = "partial"
    else:
        review_status = next(iter(reviews), None)
    origins = {answer.origin for _, answer in results if answer.origin}
    origin = next(iter(origins)) if len(origins) == 1 else "combined" if origins else None
    return QuestionAnswer(
        status, "\n\n".join(sections), sources=sources or None, origin=origin, graph_sources=graph or None,
        degraded=any(answer.degraded for _, answer in results),
        review_status=review_status,
    )
