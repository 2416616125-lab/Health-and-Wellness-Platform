from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from health_qa.domain.access import Role
from health_qa.domain.document_catalog import CatalogConflict, CatalogDocument, CatalogUnavailable
from health_qa.domain.literature import LiteratureSearchUnavailable
from health_qa.interfaces.workbench import NO_STORE, require_role, same_origin


router = APIRouter(
    prefix="/api/v1/admin/documents",
    tags=["资料目录"],
    dependencies=[Depends(require_role(Role.ADMINISTRATOR))],
)
analysis_router = APIRouter(
    prefix="/api/v1/maintenance/documents",
    tags=["资料分析"],
    dependencies=[Depends(require_role(Role.MAINTAINER))],
)


class UsageUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool
    revision: int = Field(ge=0, strict=True)


class DocumentUpdate(UsageUpdate):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
    category: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    source: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]


# 返回资料目录列表，包括文件名、显示信息、咨询启用状态和版本。
@router.get("")
def documents(request: Request, response: Response) -> list[CatalogDocument]:
    response.headers.update(NO_STORE)
    try:
        return request.app.state.document_catalog.list_documents()
    except CatalogUnavailable as error:
        raise HTTPException(503, "暂时无法读取资料目录。", headers=NO_STORE) from error


# 按文件名保存显示信息及使用设置，返回更新后带版本号的目录条目。
@router.put("/{filename}", dependencies=[Depends(same_origin)])
def update_document(filename: str, body: DocumentUpdate, request: Request, response: Response) -> CatalogDocument:
    response.headers.update(NO_STORE)
    try:
        return request.app.state.document_catalog.save(
            CatalogDocument(filename, **body.model_dump()), actor=request.state.internal_account.username,
        )
    except FileNotFoundError as error:
        raise HTTPException(404, "资料文件不存在。", headers=NO_STORE) from error
    except CatalogConflict as error:
        raise HTTPException(409, "该资料已被更新，请刷新目录后重新编辑。", headers=NO_STORE) from error
    except CatalogUnavailable as error:
        raise HTTPException(503, "暂时无法保存资料目录。", headers=NO_STORE) from error


# 按文件汇合目录、FAQ 数量、入库任务和 BM25 片段数，返回供维护人员检查的列表。
@analysis_router.get("/analysis")
def analyze_documents(request: Request, response: Response):
    response.headers.update(NO_STORE)
    state = request.app.state
    catalog = documents(request, response)
    faq_counts = state.maintenance_faq.source_counts()
    jobs = state.operations.latest_index_jobs()
    try:
        lexical_counts = state.maintenance_hybrid.lexical.source_counts()
    except LiteratureSearchUnavailable:
        lexical_counts = None
    return [{**asdict(record), "faq_counts": faq_counts.get(record.filename, {}), "index_job": jobs.get(record.filename),
             "bm25_passages": lexical_counts.get(record.filename, 0) if lexical_counts is not None else None}
            for record in catalog]


# 提交最新版本和启停值，只修改资料的咨询使用状态，返回更新后的目录条目。
@analysis_router.patch("/{filename}/usage", dependencies=[Depends(same_origin)])
def update_usage(filename: str, body: UsageUpdate, request: Request, response: Response) -> CatalogDocument:
    response.headers.update(NO_STORE)
    try:
        return request.app.state.document_catalog.set_enabled(
            filename, body.revision, body.enabled, actor=request.state.internal_account.username,
        )
    except FileNotFoundError as error:
        raise HTTPException(404, "资料文件不存在。", headers=NO_STORE) from error
    except CatalogConflict as error:
        raise HTTPException(409, "该资料已被更新，请刷新目录后重试。", headers=NO_STORE) from error
    except CatalogUnavailable as error:
        raise HTTPException(503, "暂时无法保存资料状态。", headers=NO_STORE) from error
