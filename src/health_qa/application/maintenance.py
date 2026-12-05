import logging
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class MaintenanceRejected(ValueError):
    pass


class MaintenanceJobs:
    # 连接维护任务记录存储，创建单线程执行器。
    def __init__(self, operations):
        self.operations = operations
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="health-maintenance")

    # 登记并排队执行工作函数，返回任务编号，用于查询状态和结果。
    def submit(self, kind, target, actor, execute):
        identifier = self.operations.start_job(kind, target, actor)
        try:
            self._worker.submit(self._run, identifier, execute)
        except RuntimeError:
            self.operations.finish_job(identifier, "interrupted", None)
            raise
        return identifier

    # 实际执行后台任务，将成功结果或故障写回记录，无返回值。
    def _run(self, identifier, execute):
        try:
            result = execute()
            state = "succeeded"
        except Exception as error:
            logger.warning("Maintenance job %s failed (%s)", identifier, type(error).__name__)
            message = str(error) if isinstance(error, MaintenanceRejected) else "任务执行失败，请核对依赖状态或输入文件。"
            state, result = "failed", {"message": message}
        try:
            self.operations.finish_job(identifier, state, result)
        except Exception as error:
            logger.error("Maintenance job state could not be recorded (%s)", type(error).__name__)

    # 关闭任务执行器并等待在途工作结束，无返回值。
    def close(self):
        self._worker.shutdown(wait=True)


# 按回归用例评估多路检索，返回用例数、各阶段命中统计和逐题样本。
def evaluate_retrieval(hybrid, cases):
    if not cases:
        raise MaintenanceRejected("固定回归题集为空。")
    metrics = {name: 0 for name in ("dense", "bm25", "fusion", "rerank")}
    samples = []
    for case in cases:
        result = hybrid.retrieve(case["question"], case.get("keywords"), evidence_focus=case.get("focus", "detail"))
        stages = {}
        for name, matches in zip(metrics, (result.dense, result.lexical, result.fused, result.matches), strict=True):
            top = matches[:3]
            expected = ["".join(phrase.casefold().split()) for phrase in case["phrases"]]
            rank = next((i for i, item in enumerate(top, 1)
                         if case["source"] in item.passage.source
                         and all(p in "".join(item.passage.text.casefold().split()) for p in expected)), None)
            metrics[name] += rank is not None
            stages[name] = {"rank": rank, "top": [
                {"source": item.passage.source, "page": item.passage.page} for item in top
            ]}
        samples.append({"name": case["name"], "stages": stages, "degraded": result.degraded})
    return {"count": len(samples), "hits": metrics, "samples": samples}
