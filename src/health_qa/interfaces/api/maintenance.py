import json
import logging
import os
from dataclasses import replace
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from health_qa.application.consultation_history import AnswerFeedback
from health_qa.application.faq_generation import FAQDraft, generate_drafts, verified_entry
from health_qa.application.maintenance import MaintenanceRejected, evaluate_retrieval
from health_qa.domain.access import Role
from health_qa.infrastructure.operations import OperationsConflict
from health_qa.interfaces.consult.visitor import VISITOR_PREFIX
from health_qa.interfaces.workbench import NO_STORE, require_role, same_origin


router = APIRouter(prefix="/api/v1/maintenance", dependencies=[Depends(require_role(Role.MAINTAINER))])
intake_router = APIRouter(prefix="/api/v1/admin", dependencies=[Depends(require_role(Role.ADMINISTRATOR))])
UPLOAD_LIMIT = 20 * 1024 * 1024
logger = logging.getLogger(__name__)


# 用可选的 before 编号向前翻页，返回已保存的咨询答复反馈。
@router.get("/answer-feedback")
def answer_feedback(request: Request, response: Response, before: Annotated[int | None, Query(gt=0)] = None) -> tuple[AnswerFeedback, ...]:
    response.headers.update(NO_STORE)
    rows = request.app.state.consultation_history.store.feedback(before)
    return tuple(replace(row, reporter="访客") if row.reporter.startswith(VISITOR_PREFIX) else row for row in rows)


class JobRequest(BaseModel):
    kind: Literal["index", "rebuild_bm25", "evaluate", "generate_faq"]
    filename: str = Field(default="", max_length=255)
    page: int = Field(default=1, ge=1)


class IngestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=1, max_length=255)


class NewDraftRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(max_length=255)
    entry: FAQDraft


class DraftRequest(NewDraftRequest):
    entry_id: str | None = Field(default=None, max_length=64)
    revision: str | None = Field(default=None, max_length=64)


class StatusUpdate(BaseModel):
    action: Literal["publish", "disable"]
    revision: str = Field(max_length=64)


# 根据目录和文件名构造受限的 PDF 路径，文件名或路径不合要求时抛出 HTTP 错误。
def pdf_path(directory: Path, filename: str) -> Path:
    if (not filename or filename != Path(filename).name or "\x00" in filename
            or "\\" in filename or Path(filename).suffix.lower() != ".pdf"):
        raise HTTPException(422, "请选择有效的 PDF 文件名。", headers=NO_STORE)
    path = directory / filename
    if path.is_symlink():
        raise HTTPException(422, "请选择资料目录内的 PDF 文件。", headers=NO_STORE)
    return path


# 从配置的资料目录查找并返回已存在的 PDF 路径。找不到时报告 404。
def existing_pdf(request, filename):
    path = pdf_path(request.app.state.document_catalog.directory, filename)
    if not path.is_file():
        raise HTTPException(404, "资料文件不存在。", headers=NO_STORE)
    return path


# 计算整个 PDF 的 SHA-256，返回用于识别文件版本的十六进制字符串。
def read_version(pdf):
    with pdf.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


# 从指定 PDF 提取可引用的文字片段，返回含页码和原文的列表。
def extract(pdf):
    from health_qa.infrastructure.retrieval.pdf import read_pdf
    return read_pdf(pdf)


# 按条目编号获取一条 FAQ 的存储记录。缺失时抛出 HTTP 404。
def stored_faq(request, entry_id):
    entry = next((entry for entry in faq_rows(request) if entry["id"] == entry_id), None)
    if entry is None:
        raise HTTPException(404, "FAQ 条目不存在。", headers=NO_STORE)
    return entry


# 返回带版本号的 FAQ 列表。存储文件尚未建立时返回空列表。
def faq_rows(request, *, include_revision=True):
    store = request.app.state.maintenance_faq
    return store.list_entries(include_revision=include_revision) if store.path.is_file() else []


# 返回资料目录内可选的 PDF 文件名，按名称排序。
@router.get("/documents")
def available_documents(request: Request, response: Response):
    response.headers.update(NO_STORE)
    directory = request.app.state.document_catalog.directory
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir() if p.is_file() and not p.is_symlink() and p.suffix.lower() == ".pdf")


# 读取指定资料并返回可在浏览器内打开的 PDF 文件响应。
@intake_router.get("/documents/{filename}/file")
def view_document(filename: str, request: Request):
    path = existing_pdf(request, filename)
    return FileResponse(path, filename=path.name, content_disposition_type="inline", media_type="application/pdf",
                        headers={**NO_STORE, "X-Content-Type-Options": "nosniff",
                                 "Cross-Origin-Resource-Policy": "same-origin"})


# 读取并验证上传内容，写入指定 PDF 后返回实际文件名。
@intake_router.post("/documents", dependencies=[Depends(same_origin)], status_code=201)
async def upload_document(request: Request, response: Response, filename: Annotated[str, Query(max_length=255)]):
    response.headers.update(NO_STORE)
    directory = request.app.state.document_catalog.directory
    target = pdf_path(directory, filename)
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/pdf":
        raise HTTPException(415, "请选择 PDF 文件。", headers=NO_STORE)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with NamedTemporaryFile(dir=directory) as temporary:
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > UPLOAD_LIMIT:
                    raise HTTPException(413, "PDF 超出 20 MB 上限。", headers=NO_STORE)
                temporary.write(chunk)
            temporary.seek(0)
            if not temporary.read(1024).lstrip().startswith(b"%PDF-"):
                raise HTTPException(422, "文件内容不是有效的 PDF。", headers=NO_STORE)
            os.link(temporary.name, target)
    except FileExistsError as error:
        raise HTTPException(409, "已存在同名资料，请改名后重试。", headers=NO_STORE) from error
    return {"filename": target.name}


# 返回维护任务列表，包含当前状态、执行时间和已有结果。
@router.get("/jobs")
def list_jobs(request: Request, response: Response):
    response.headers.update(NO_STORE)
    return request.app.state.operations.jobs()


# 接收入库、重建索引、回归评估或生成 FAQ 等任务，返回安排的任务 ID。
@router.post("/jobs", dependencies=[Depends(same_origin)], status_code=202)
def submit_job(body: JobRequest, request: Request, response: Response):
    response.headers.update(NO_STORE)
    return _submit_job(body, request)


# 把指定 PDF 转成入库任务提交，返回用于追踪进度的任务 ID。
@intake_router.post("/ingestion-jobs", dependencies=[Depends(same_origin)], status_code=202)
def submit_ingestion(body: IngestionRequest, request: Request, response: Response):
    response.headers.update(NO_STORE)
    return _submit_job(JobRequest(kind="index", filename=body.filename), request)


# 根据任务类型准备后台执行函数。返回任务 ID，已有任务运行时报告 409。
def _submit_job(body: JobRequest, request: Request):
    state = request.app.state
    settings = state.runtime_settings
    job = body.kind
    pdf = existing_pdf(request, body.filename) if job in ("index", "generate_faq") else None
    if job == "index":
        # 为指定 PDF 更新文献向量及词法索引，返回入库过程的统计信息。
        def execute():
            return state.literature.maintain_index(settings.literature_lexical_path, pdf)
    elif job == "rebuild_bm25":
        # 从已有文献片段重建 BM25 索引，返回片段数量及相关结果。
        def execute():
            return state.literature.rebuild_lexical(settings.literature_lexical_path)
    elif job == "evaluate":
        # 读取配置的检索评估用例并执行检索回归，返回命中指标及逐题结果。
        def execute():
            cases = json.loads(settings.literature_evaluation_path.read_text(encoding="utf-8"))
            return evaluate_retrieval(state.maintenance_hybrid, cases)
    else:
        if state.agent_model is None:
            raise HTTPException(503, "配置 Agent 模型后可从指定页生成候选。", headers=NO_STORE)

        # 以指定 PDF 页生成 FAQ 候选，核对文件版本及引用后保存草稿，返回新草稿数。
        def execute():
            version = read_version(pdf)
            passages = [passage for passage in extract(pdf) if passage.page == body.page]
            if not passages:
                raise MaintenanceRejected("该页没有可提取的文字。")
            drafts = generate_drafts(passages, state.agent_model.request_json)
            if read_version(pdf) != version:
                raise MaintenanceRejected("资料已变更，请重试。")
            entries = [verified_entry(draft, {passage.id: passage for passage in passages}) for draft in drafts.entries]
            return {"drafts": state.maintenance_faq.import_drafts(pdf.name, version, entries)}
    try:
        job_id = state.maintenance_jobs.submit(job, pdf.name if pdf else "", request.state.internal_account.username, execute)
    except OperationsConflict as error:
        raise HTTPException(409, "已有维护任务正在运行。", headers=NO_STORE) from error
    return {"id": job_id}


# 返回维护工作台可编辑的 FAQ 条目及其版本号。
@router.get("/faq")
def list_faq(request: Request, response: Response):
    response.headers.update(NO_STORE)
    return faq_rows(request)


# 系统管理人员可核对已保存的 FAQ，审核和发布仍通过维护接口办理。
@intake_router.get("/faq")
def list_admin_faq(request: Request, response: Response):
    response.headers.update(NO_STORE)
    return faq_rows(request, include_revision=False)


# 按 PDF 文件名和页码返回可供选择的原文片段。无可读片段时报告错误。
@router.get("/faq/passages")
@intake_router.get("/faq/passages")
def faq_passages(request: Request, response: Response, filename: Annotated[str, Query(max_length=255)],
                 page: Annotated[int, Query(ge=1)]):
    response.headers.update(NO_STORE)
    pdf = existing_pdf(request, filename)
    try:
        passages = [passage for passage in extract(pdf) if passage.page == page]
    except Exception as error:
        logger.warning("PDF passage extraction failed (%s)", type(error).__name__)
        raise HTTPException(422, "无法读取该 PDF 的原文。", headers=NO_STORE) from error
    return passages


# 核对 PDF 版本、页码及引用内容，返回文件名、版本和可入库的 FAQ 对象。
def _verified_faq(body: NewDraftRequest, request: Request):
    pdf = existing_pdf(request, body.filename)
    try:
        version = read_version(pdf)
        entry = verified_entry(body.entry, {item.id: item for item in extract(pdf)})
        if read_version(pdf) != version:
            raise ValueError("PDF changed")
    except Exception as error:
        raise HTTPException(422, "引文无法在所选 PDF 片段中核对。", headers=NO_STORE) from error
    return pdf.name, version, entry


# 验证管理员提交的 FAQ 后保存为草稿，返回成功写入的条数。
@intake_router.post("/faq", dependencies=[Depends(same_origin)])
def add_faq(body: NewDraftRequest, request: Request, response: Response):
    response.headers.update(NO_STORE)
    filename, version, entry = _verified_faq(body, request)
    return {"saved": request.app.state.maintenance_faq.import_drafts(filename, version, [entry])}


# 维护人员可新建或更新 FAQ 草稿，返回写入条数。更新时核对条目版本。
@router.post("/faq", dependencies=[Depends(same_origin)])
def save_faq(body: DraftRequest, request: Request, response: Response):
    response.headers.update(NO_STORE)
    filename, version, entry = _verified_faq(body, request)
    store = request.app.state.maintenance_faq
    if body.entry_id:
        if not body.revision or not store.revise(body.entry_id, filename, version, entry, revision=body.revision):
            raise HTTPException(409, "记录已变更，或文件版本、标准问题不匹配。", headers=NO_STORE)
        return {"saved": 1}
    return {"saved": store.import_drafts(filename, version, [entry])}


# 发布前复核文件版本和原文，或直接停用条目。返回条目的新状态。
@router.put("/faq/{entry_id}", dependencies=[Depends(same_origin)])
def review_faq(entry_id: str, body: StatusUpdate, request: Request, response: Response):
    response.headers.update(NO_STORE)
    row = stored_faq(request, entry_id)
    if body.action == "publish":
        pdf = existing_pdf(request, row["source"])
        try:
            valid = read_version(pdf) == row["version"] and any(
                passage.id == row["passage"]["id"] and row["passage"]["text"] in passage.text for passage in extract(pdf)
            )
        except Exception as error:
            raise HTTPException(422, "无法核对 PDF 原文。", headers=NO_STORE) from error
        if not valid:
            raise HTTPException(409, "文件版本或引文已变化，请重新审核。", headers=NO_STORE)
    status = "published" if body.action == "publish" else "disabled"
    if not request.app.state.maintenance_faq.change_status(entry_id, status, revision=body.revision):
        raise HTTPException(409, "条目状态已变更，请刷新后重试。", headers=NO_STORE)
    return {"status": status}


# 返回脱敏的运行异常及当前问答模式，供维护人员定位问题。
@router.get("/diagnostics")
def diagnostics(request: Request, response: Response):
    response.headers.update(NO_STORE)
    state = request.app.state
    return {"events": state.operations.incidents(diagnostic=True), "route": "agent" if state.qa_agent_enabled else "legacy"}


# 返回近期脱敏日志条目，用于追踪运行问题。
@router.get("/logs")
def recent_logs(request: Request, response: Response):
    response.headers.update(NO_STORE)
    return request.app.state.diagnostic_logs.recent()
