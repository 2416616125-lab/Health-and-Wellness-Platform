import logging
from collections.abc import Callable
from time import monotonic
from uuid import uuid4

from health_qa.application.answers import QuestionAnswer


TRACE_LOGGER_NAME = "health_qa.consultation_trace"
TRACE_TEMPLATE = "Consultation trace %s %s"
logger = logging.getLogger(TRACE_LOGGER_NAME)


class ConsultationTrace:
    # 建立一个空的阶段记录列表，供当前请求累计诊断事件。
    def __init__(self):
        self.steps: list[str] = []

    # 记录阶段和允许记录的短字段，不返回结果。
    def record(self, stage: str, **fields: str | int) -> None:
        details = " ".join(f"{key}={value}" for key, value in fields.items())
        self.steps.append(f"{stage} {details}".rstrip())


# 执行带追踪对象的问答，把过程概要写入日志后返回原答复。
def trace_answer(mode: str, execute: Callable[[ConsultationTrace], QuestionAnswer]) -> QuestionAnswer:
    trace = ConsultationTrace()
    started = monotonic()
    try:
        answer = execute(trace)
    except Exception:
        trace.record("result", status="error")
        raise
    else:
        if not trace.steps and mode == "agent":
            trace.record("execution", path="reuse")
        trace.record("result", status=answer.status, origin=answer.origin or "none",
                     graph_records=len(answer.graph_sources or ()), passages=len(answer.sources or ()))
        return answer
    finally:
        logger.info(TRACE_TEMPLATE, uuid4().hex[:12], " | ".join((
            f"mode={mode} elapsed_ms={int((monotonic() - started) * 1000)}", *trace.steps,
        )))
