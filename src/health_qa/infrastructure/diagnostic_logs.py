import logging
from collections import deque
from contextlib import contextmanager
from datetime import UTC, datetime

from health_qa.application.consultation_trace import TRACE_LOGGER_NAME, TRACE_TEMPLATE


# These templates carry operation names, phases and error types. Raw exception messages stay out.
_TEMPLATES = {
    "main": {"Workbench storage unavailable", "Consultation history storage unavailable"},
    "application.maintenance": {"Maintenance job %s failed (%s)",
                                "Maintenance job state could not be recorded (%s)"},
    "application.agents.consultation_agent": {"Consultation model format failed (%s)",
                                              "Consultation retrieval routing failed (%s)",
                                              "Consultation model turn failed (%s)",
                                              "Consultation evidence review failed (%s)",
                                              "Consultation evidence rewrite failed (%s)"},
    "application.hybrid_retrieval": {"Literature retrieval degraded (%s)"},
    "application.question_reuse": {"Question reuse bypassed (%s)"},
    "infrastructure.operations": {"Workbench event write failed"},
    "infrastructure.llm.deepseek_consultation": {"DeepSeek consultation request failed (%s, HTTP %s)"},
    "infrastructure.llm.deepseek": {"DeepSeek literature summary or evidence review failed (%s)"},
    "infrastructure.retrieval.local_search": {"Local literature search failed (%s)"},
    "infrastructure.retrieval.local_hybrid": {"Local literature prewarm failed (%s)",
                                             "Local literature prewarm incomplete (%s)"},
    "infrastructure.retrieval.reranker": {"Local reranker failed (%s)"},
    "interfaces.api.qa": {"Consultation stream failed (%s)"},
    "interfaces.api.consultations": {"Saved consultation failed (%s)"},
    "interfaces.api.maintenance": {"PDF passage extraction failed (%s)"},
}


class DiagnosticLogs(logging.Handler):
    # 配置诊断日志处理器及有限容量的内存记录。
    def __init__(self):
        super().__init__(logging.INFO)
        self._entries: deque[dict[str, str]] = deque(maxlen=200)
        self._traces: deque[dict[str, str]] = deque(maxlen=200)

    # 从日志消息中挑选可公开给维护人员的字段，符合条件的记录写入缓存。
    def emit(self, record: logging.LogRecord) -> None:
        module = record.name.removeprefix("health_qa.")
        is_trace = record.name == TRACE_LOGGER_NAME and record.msg == TRACE_TEMPLATE and record.levelno == logging.INFO
        if not is_trace and (record.levelno < logging.WARNING or not isinstance(record.msg, str)
                             or record.msg not in _TEMPLATES.get(module, ())):
            return
        destination = self._traces if is_trace else self._entries
        destination.append({
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "module": module,
            "message": record.getMessage()[:2048 if is_trace else 360],
        })

    # 取出缓存的脱敏日志，按时间从新到旧返回。
    def recent(self) -> list[dict[str, str]]:
        with self.lock:
            entries = [*reversed(self._entries), *reversed(self._traces)]
        return sorted(entries, key=lambda entry: entry["time"], reverse=True)


# 在上下文有效期间安装日志采集器并交给调用方，退出时解除安装。
@contextmanager
def capture_diagnostic_logs():
    logger = logging.getLogger("health_qa")
    trace_logger = logging.getLogger(TRACE_LOGGER_NAME)
    previous_level, previous_propagation = trace_logger.level, trace_logger.propagate
    handler = DiagnosticLogs()
    fallback = logging.lastResort if not logger.hasHandlers() else None
    if fallback is not None:
        logger.addHandler(fallback)
    logger.addHandler(handler)
    trace_logger.addHandler(handler)
    trace_logger.setLevel(logging.INFO)
    trace_logger.propagate = False
    try:
        yield handler
    finally:
        trace_logger.removeHandler(handler)
        trace_logger.setLevel(previous_level)
        trace_logger.propagate = previous_propagation
        logger.removeHandler(handler)
        if fallback is not None:
            logger.removeHandler(fallback)
        handler.close()
