import asyncio
import logging
import sqlite3
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from neo4j import GraphDatabase

from health_qa.application.agents.consultation_agent import build_consultation_agent
from health_qa.application.agents.consultation_tools import consultation_tools
from health_qa.application.agents.qa_workflow import build_qa_workflow
from health_qa.application.consultation_history import ConsultationHistory
from health_qa.application.consultation_memory import ConsultationMemory
from health_qa.application.internal_access import InternalAccess
from health_qa.application.maintenance import MaintenanceJobs
from health_qa.application.question_reuse import QuestionReuse
from health_qa.config import Settings
from health_qa.domain.access import Role
from health_qa.domain.document_catalog import CatalogUnavailable
from health_qa.infrastructure.diagnostic_logs import capture_diagnostic_logs
from health_qa.infrastructure.document_catalog import SQLiteDocumentCatalog
from health_qa.infrastructure.consultation_history import SQLiteConsultationStore
from health_qa.infrastructure.consultation_memory import RedisConsultationMemoryStore
from health_qa.infrastructure.graph.health import Neo4jHealthGraphLookup
from health_qa.infrastructure.graph.management import Neo4jGraphManagement
from health_qa.infrastructure.graph.nl2cypher import NL2CypherReader
from health_qa.infrastructure.internal_accounts import InternalAccountStore
from health_qa.infrastructure.llm.deepseek import DeepSeekLiteratureSummarizer
from health_qa.infrastructure.llm.deepseek_consultation import DeepSeekConsultationModel
from health_qa.infrastructure.operations import SQLiteOperations
from health_qa.infrastructure.retrieval.faq_store import SQLiteFAQ
from health_qa.infrastructure.retrieval.local_hybrid import (
    create_local_hybrid,
    prewarm_local_hybrid,
)
from health_qa.infrastructure.retrieval.local_search import LocalLiteratureSearch
from health_qa.interfaces.api.document_catalog import analysis_router, router as document_catalog_router
from health_qa.interfaces.api.consultations import router as saved_consultation_router
from health_qa.interfaces.api.admin_operations import operations_router, consult_router as business_consult_router
from health_qa.interfaces.api.health import router as health_router
from health_qa.interfaces.api.health import status_router
from health_qa.interfaces.api.graph_management import router as graph_management_router
from health_qa.interfaces.api.maintenance import intake_router, router as maintenance_router
from health_qa.interfaces.api.qa import router as qa_router
from health_qa.interfaces.consult import CONSULT_DIR
from health_qa.interfaces.consult import router as consult_router
from health_qa.interfaces.workbench import require_role, same_origin
from health_qa.interfaces.workbench import router as workbench_router


logger = logging.getLogger(__name__)


# 等待检索预热任务真正结束；外层取消时也等后台线程收尾，然后继续传播取消状态。
async def _wait_for_prewarm(task: asyncio.Task[None]) -> None:
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # Cancelling the coroutine does not interrupt the worker thread.
        await task
        raise


# 用连接地址和凭据构造 Neo4j 驱动，设置连接和取连接的超时。调用方负责关闭驱动。
def _neo4j_driver(uri: str, username: str, password: str):
    return GraphDatabase.driver(
        uri, auth=(username, password), connection_timeout=3,
        connection_acquisition_timeout=5, max_transaction_retry_time=0,
    )


# 根据管理凭据和本机回退配置返回图谱写入驱动。没有可用配置时返回 None。
def _graph_admin_driver(settings: Settings):
    password = settings.neo4j_admin_password.get_secret_value()
    if settings.neo4j_admin_username and password:
        return _neo4j_driver(settings.neo4j_uri, settings.neo4j_admin_username, password)
    if settings.neo4j_admin_use_local_account and urlsplit(settings.neo4j_uri).hostname in {"localhost", "127.0.0.1", "::1"}:
        local_password = settings.neo4j_password.get_secret_value()
        if local_password:
            return _neo4j_driver(settings.neo4j_uri, settings.neo4j_username, local_password)
    return None


# 在 FastAPI 服务期间初始化共享依赖并存入 app.state，退出上下文时关闭资源。
@asynccontextmanager
async def _runtime(app: FastAPI):
    # 应用启动时在这里组装数据库、模型和工具。接口通过 app.state 复用它们。
    settings = Settings()
    app.state.runtime_settings = settings
    accounts = InternalAccountStore(settings.internal_accounts_path)
    try:
        accounts.remove_retired_consultants()
    except sqlite3.Error:
        logger.warning("Retired consultation accounts could not be removed")
    app.state.internal_access = InternalAccess(
        accounts.authenticate,
        demo_enabled=settings.internal_demo_accounts_enabled,
    )
    catalog = SQLiteDocumentCatalog(settings.document_catalog_path, settings.literature_documents_path)
    operations = SQLiteOperations(settings.document_catalog_path)
    try:
        catalog.initialize()
        operations.initialize()
    except (CatalogUnavailable, sqlite3.Error):
        logger.warning("Workbench storage unavailable")
    app.state.document_catalog = catalog
    app.state.operations = operations
    consultation_store = SQLiteConsultationStore(settings.consultation_database_path)
    try:
        consultation_store.initialize()
    except (OSError, sqlite3.Error):
        logger.warning("Consultation history storage unavailable")
    # SQLite 保存工作台里可重新打开的问答。Redis 保存 Agent 本轮要用的短期上下文。
    memory_store = RedisConsultationMemoryStore(settings.redis_url.get_secret_value(), settings.redis_memory_prefix)
    memory = ConsultationMemory(memory_store)
    app.state.consultation_memory = memory
    app.state.consultation_history = ConsultationHistory(consultation_store, memory)
    password = settings.neo4j_password.get_secret_value()
    app.state.neo4j_database = settings.neo4j_database
    app.state.neo4j_driver = _neo4j_driver(settings.neo4j_uri, settings.neo4j_username, password) if password else None
    driver = app.state.neo4j_driver
    admin_driver = _graph_admin_driver(settings)
    reader = driver or admin_driver
    app.state.graph_management = Neo4jGraphManagement(reader, admin_driver, settings.neo4j_database) if reader else None
    graph_lookup = (
        Neo4jHealthGraphLookup(driver, settings.neo4j_database)
        if driver is not None
        else None
    )
    app.state.graph_lookup = graph_lookup
    literature = LocalLiteratureSearch(
        settings.literature_model_path, settings.literature_database_path, disabled_sources=catalog.disabled_sources,
    )
    summarizer = None
    agent_model = None
    prewarm_task = None
    jobs = MaintenanceJobs(operations)
    app.state.maintenance_jobs = jobs
    try:
        api_key = settings.deepseek_api_key.get_secret_value().strip()
        app.state.qa_agent_enabled = settings.qa_agent_enabled
        app.state.consultation_agent = None
        app.state.hybrid = None
        faq = SQLiteFAQ(settings.faq_database_path, disabled_sources=catalog.disabled_sources)
        app.state.maintenance_faq = faq
        app.state.maintenance_hybrid = create_local_hybrid(settings, literature, disabled_sources=catalog.disabled_sources)
        if api_key and settings.qa_agent_enabled:
            agent_model = DeepSeekConsultationModel(api_key, settings.deepseek_model, trust_env=settings.deepseek_trust_env)
            hybrid = app.state.maintenance_hybrid
            app.state.hybrid = hybrid
            agent_graph = None
            if driver is not None:
                graph_read = NL2CypherReader(driver, settings.neo4j_database, agent_model.request_json)
                agent_graph = Neo4jHealthGraphLookup(driver, settings.neo4j_database, generated_read=graph_read.query)
                app.state.graph_lookup = agent_graph
            # 同一个 DeepSeek 客户端用于意图规划、工具对话和证据审核，各环节使用不同提示。
            app.state.consultation_agent = build_consultation_agent(
                agent_model,
                consultation_tools(agent_graph, literature, faq, hybrid=hybrid, product_graph=graph_lookup),
                agent_model.request_json,
                retrieval_routing=agent_model.request_route,
                graph_lookup=agent_graph,
                fallback_graph_lookup=graph_lookup,
            )
        elif api_key:
            summarizer = DeepSeekLiteratureSummarizer(api_key, settings.deepseek_model, trust_env=settings.deepseek_trust_env)
        app.state.qa_workflow = build_qa_workflow(graph_lookup, literature, summarizer)
        app.state.question_reuse = QuestionReuse()
        app.state.literature = literature
        app.state.summarizer = summarizer
        app.state.agent_model = agent_model
        if settings.literature_prewarm_enabled and app.state.hybrid is not None:
            prewarm_task = asyncio.create_task(
                asyncio.to_thread(prewarm_local_hybrid, app.state.hybrid)
            )
        yield
    finally:
        try:
            if prewarm_task is not None:
                await _wait_for_prewarm(prewarm_task)
        finally:
            await asyncio.to_thread(jobs.close)
            try:
                memory_store.close()
                if agent_model is not None:
                    await agent_model.close()
                if summarizer is not None:
                    summarizer.close()
            finally:
                try:
                    literature.close()
                finally:
                    try:
                        if admin_driver is not None:
                            admin_driver.close()
                    finally:
                        if driver is not None:
                            driver.close()


# 包装应用的启动和关闭流程，服务运行期间提供诊断日志采集和数据库等共享依赖。
@asynccontextmanager
async def lifespan(app: FastAPI):
    with capture_diagnostic_logs() as logs:
        app.state.diagnostic_logs = logs
        async with _runtime(app):
            yield


app = FastAPI(title="岭康大健康循证智库", lifespan=lifespan)


# 把未处理的 SQLite 异常转换为带统一提示的 HTTP 503 JSON。
@app.exception_handler(sqlite3.Error)
async def storage_error(_request: Request, _error: sqlite3.Error):
    return JSONResponse({"detail": "工作台数据暂不可用。"}, status_code=503, headers={"Cache-Control": "no-store"})


app.include_router(health_router)
app.include_router(status_router, dependencies=[Depends(require_role(Role.MAINTAINER))])
app.include_router(workbench_router)
app.include_router(document_catalog_router)
app.include_router(graph_management_router)
app.include_router(intake_router)
app.include_router(operations_router)
app.include_router(analysis_router)
app.include_router(business_consult_router)
app.include_router(maintenance_router)
app.include_router(qa_router, dependencies=[Depends(same_origin)])
app.include_router(saved_consultation_router, dependencies=[Depends(same_origin)])
app.include_router(consult_router)
app.mount(
    "/consult/assets",
    StaticFiles(directory=CONSULT_DIR / "assets"),
    name="consult_assets",
)
