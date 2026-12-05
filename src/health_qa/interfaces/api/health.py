from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from neo4j import Query
from neo4j.exceptions import DriverError, Neo4jError
from health_qa.infrastructure.operations import note_occurrence

router = APIRouter(tags=["health"])
status_router = APIRouter(tags=["health"])


# 返回 status 为 ok，供调用方确认 HTTP 进程能正常响应。
@router.get("/health")
def health():
    return {"status": "ok"}


# 执行给定的 Neo4j 探测查询，返回 ready、not_configured 或 unavailable。
def neo4j_status(request: Request, query: str | Query) -> str:
    driver = request.app.state.neo4j_driver
    if driver is None:
        return "not_configured"

    try:
        driver.execute_query(
            query,
            database_=request.app.state.neo4j_database,
            routing_="r",
        )
    except (DriverError, Neo4jError):
        return "unavailable"
    return "ready"


# 检查 Neo4j 是否就绪。就绪返回 ready，其他状态使用 HTTP 503。
@router.get("/health/ready", responses={503: {"description": "Neo4j 不可用"}})
def readiness(request: Request):
    status = neo4j_status(request, "RETURN 1")
    if status == "ready":
        return {"status": "ready"}
    return JSONResponse(status_code=503, content={"status": f"neo4j_{status}"})


# 汇总图谱、模型、检索和短期记忆等已配置组件的状态，返回总体状态和组件状态表。
@status_router.get("/health/dependencies")
def dependencies(request: Request):
    state = request.app.state
    model = state.agent_model if state.qa_agent_enabled else state.summarizer
    memory = getattr(state, "consultation_memory", None)
    statuses = {
        "neo4j": neo4j_status(request, Query("RETURN 1", timeout=1.0)),
        "milvus_lite": state.literature.health_status,
        "deepseek": model.health_status if model is not None else "not_configured",
        "cache": state.question_reuse.health_status,
    }
    if memory is not None:
        statuses["redis"] = memory.health_status
    hybrid = getattr(state, "hybrid", None)
    if hybrid is not None:
        statuses.update(bm25=hybrid.lexical.health_status, reranker=hybrid.reranker.health_status)
    for name, status in statuses.items():
        if status in {"unavailable", "degraded"}:
            note_occurrence(getattr(state, "operations", None), name)
    if any(status in {"not_configured", "unavailable", "degraded"} for status in statuses.values()):
        overall = "degraded"
    elif "not_checked" in statuses.values():
        overall = "not_checked"
    else:
        overall = "ready"
    return JSONResponse({"status": overall, "dependencies": statuses}, headers={"Cache-Control": "no-store"})
