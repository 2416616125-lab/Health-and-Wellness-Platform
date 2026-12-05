import sqlite3
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from health_qa.domain.access import Role
from health_qa.infrastructure.operations import DEFAULT_SETTINGS, OperationsConflict
from health_qa.interfaces.workbench import NO_STORE, require_role, same_origin


operations_router = APIRouter(prefix="/api/v1/maintenance", dependencies=[Depends(require_role(Role.MAINTAINER))])
consult_router = APIRouter(prefix="/api/v1/consult")
Example = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]


class BusinessUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(ge=0, strict=True)
    notice: Annotated[str, StringConstraints(strip_whitespace=True, max_length=360)]
    health_examples: list[Example] = Field(max_length=8)
    product_examples: list[Example] = Field(max_length=8)


class IncidentUpdate(BaseModel):
    status: Literal["open", "investigating", "resolved"]
    note: Annotated[str, StringConstraints(strip_whitespace=True, max_length=360)] = ""


# 构造一个表示工作台存储故障的 HTTP 503 异常，调用方抛出后由 FastAPI 转成响应。
def operations_unavailable():
    return HTTPException(503, "工作台数据暂不可用，请稍后再试。", headers=NO_STORE)


# 读取近期操作记录，返回包含操作者、操作内容和时间的列表。读取失败时返回 503。
@operations_router.get("/history")
def history(request: Request, response: Response):
    response.headers.update(NO_STORE)
    try:
        return request.app.state.operations.history()
    except sqlite3.Error as error:
        raise operations_unavailable() from error


# 返回公告、两类示例问题及版本号。咨询接口读库失败时返回默认值，维护接口报告 503。
@operations_router.get("/settings")
@consult_router.get("/settings")
def get_settings(request: Request, response: Response):
    response.headers.update(NO_STORE)
    try:
        return request.app.state.operations.settings()
    except sqlite3.Error as error:
        if request.url.path.startswith("/api/v1/consult/"):
            return {"revision": 0, **DEFAULT_SETTINGS}
        raise operations_unavailable() from error


# 根据提交的 revision 保存公告和示例，并返回新版本的设置。版本落后时返回 409。
@operations_router.put("/settings", dependencies=[Depends(same_origin)])
def save_settings(body: BusinessUpdate, request: Request, response: Response):
    response.headers.update(NO_STORE)
    settings = body.model_dump(exclude={"revision"})
    try:
        return request.app.state.operations.save_settings(body.revision, settings, request.state.internal_account.username)
    except OperationsConflict as error:
        raise HTTPException(409, "设置已被更新，请刷新后重试。", headers=NO_STORE) from error
    except sqlite3.Error as error:
        raise operations_unavailable() from error


# 返回运行异常的状态、发生次数和处置备注等信息。
@operations_router.get("/incidents")
def incidents(request: Request, response: Response):
    response.headers.update(NO_STORE)
    try:
        return request.app.state.operations.incidents()
    except sqlite3.Error as error:
        raise operations_unavailable() from error


# 按 code 更新异常的状态及备注，返回新的 status。没有该异常记录时返回 404。
@operations_router.put("/incidents/{code}", dependencies=[Depends(same_origin)])
def update_incident(code: str, body: IncidentUpdate, request: Request, response: Response):
    response.headers.update(NO_STORE)
    try:
        request.app.state.operations.update_incident(code, body.status, body.note, request.state.internal_account.username)
    except KeyError as error:
        raise HTTPException(404, "异常记录不存在。", headers=NO_STORE) from error
    except sqlite3.Error as error:
        raise operations_unavailable() from error
    return {"status": body.status}
