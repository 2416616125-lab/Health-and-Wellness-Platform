from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from health_qa.domain.access import Role
from health_qa.domain.graph_management import (
    GraphEditConflict, GraphEditInvalid, GraphManagementUnavailable, GraphRecordMissing, management_schema,
)
from health_qa.infrastructure.graph.management import Neo4jGraphManagement
from health_qa.interfaces.workbench import NO_STORE, require_role, same_origin


router = APIRouter(
    prefix="/api/v1/admin/graph", tags=["知识图谱管理"],
    dependencies=[Depends(require_role(Role.ADMINISTRATOR)), Depends(same_origin)],
)
EntityKind = Literal["Disease", "Symptom", "Drug", "Food", "Check", "Department", "Producer"]
RelationKind = Literal[
    "has_symptom", "need_check", "acompany_with", "belongs_to", "recommand_eat",
    "do_eat", "no_eat", "recommand_drug", "command_drug", "drugs_of",
]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255)]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]
Lines = Annotated[list[Name], Field(max_length=50)]
RecordId = Annotated[str, StringConstraints(min_length=1, max_length=128)]
Revision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class GraphBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EntityWrite(GraphBody):
    name: Name
    fields: dict[str, Text | Lines | None] = Field(default_factory=dict, max_length=8)


class EntityUpdate(EntityWrite):
    revision: Revision


class RelationWrite(GraphBody):
    kind: RelationKind
    start_id: RecordId
    end_id: RecordId
    source: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""


class RelationUpdate(RelationWrite):
    revision: Revision


class RelationRemoval(GraphBody):
    id: RecordId
    revision: Revision


class RelationBatchRemoval(GraphBody):
    items: list[RelationRemoval] = Field(min_length=1, max_length=30)


# 向接口提供 Neo4j 管理服务，并把实体缺失、版本冲突、输入不合法和服务异常转换成 HTTP 错误。
def graph_service(request: Request, response: Response):
    response.headers.update(NO_STORE)
    service = getattr(request.app.state, "graph_management", None)
    if service is None:
        raise HTTPException(503, "Neo4j 未配置或无法连接。", headers=NO_STORE)
    try:
        yield service
    except GraphRecordMissing as error:
        raise HTTPException(404, str(error), headers=NO_STORE) from error
    except GraphEditConflict as error:
        raise HTTPException(409, str(error), headers=NO_STORE) from error
    except GraphEditInvalid as error:
        raise HTTPException(422, str(error), headers=NO_STORE) from error
    except GraphManagementUnavailable as error:
        raise HTTPException(503, str(error), headers=NO_STORE) from error


GraphService = Annotated[Neo4jGraphManagement, Depends(graph_service)]
Offset = Annotated[int, Query(ge=0, le=100_000)]
Limit = Annotated[int, Query(ge=1, le=100)]


# 返回实体类型、可编辑字段和关系方向等定义。writable 告诉调用方是否配置了写入驱动。
@router.get("/schema")
def schema(request: Request, response: Response):
    response.headers.update(NO_STORE)
    service = getattr(request.app.state, "graph_management", None)
    return {**management_schema(), "writable": service is not None and service.writer is not None}


# 按实体类型和名称关键词分页查询，返回该页实体及分页信息。
@router.get("/entities/{kind}")
def entities(kind: EntityKind, graph: GraphService,
             q: Annotated[str, Query(max_length=255)] = "", offset: Offset = 0, limit: Limit = 30):
    return graph.list_entities(kind, q.strip(), offset, limit)


# 用实体类型与记录 ID 获取单条节点详情，包括可编辑字段和版本。
@router.get("/entities/{kind}/{id_}")
def entity(kind: EntityKind, id_: RecordId, graph: GraphService):
    return graph.entity(kind, id_)


# 用名称和字段新建指定类型的节点，登记操作者，返回新节点详情和 HTTP 201。
@router.post("/entities/{kind}", status_code=201)
def create_entity(kind: EntityKind, body: EntityWrite, request: Request, graph: GraphService):
    return graph.create_entity(request.state.internal_account.username, kind, body.name, body.fields)


# 提交记录 ID、旧版本、名称和字段，返回更新后的节点。版本过期时返回 409。
@router.patch("/entities/{kind}/{id_}")
def update_entity(kind: EntityKind, id_: RecordId, body: EntityUpdate, request: Request, graph: GraphService):
    return graph.update_entity(
        request.state.internal_account.username, kind, id_, body.revision, body.name, body.fields,
    )


# 用记录 ID 和版本删除节点。成功时返回空的 HTTP 204。
@router.delete("/entities/{kind}/{id_}", status_code=204)
def delete_entity(kind: EntityKind, id_: RecordId, revision: Revision, request: Request, graph: GraphService):
    graph.delete_entity(request.state.internal_account.username, kind, id_, revision)


# 按节点、关系类型和分页参数查询，返回连接该节点的关系及其端点信息。
@router.get("/entities/{kind}/{id_}/relations")
def relations(kind: EntityKind, id_: RecordId, graph: GraphService, offset: Offset = 0, limit: Limit = 30,
              relation_type: Annotated[str, Query(max_length=128)] = ""):
    return graph.relations(kind, id_, offset, limit, relation_type)


# 检查批量关系 ID 无重复，把 ID 和各自版本交给服务删除，成功返回空的 HTTP 204。
@router.post("/entities/{kind}/{id_}/relations/batch-delete", status_code=204)
def delete_relations(kind: EntityKind, id_: RecordId, body: RelationBatchRemoval, request: Request,
                     graph: GraphService):
    revisions = {item.id: item.revision for item in body.items}
    if len(revisions) != len(body.items):
        raise GraphEditInvalid("同一条关系只能选择一次。")
    graph.delete_relations(request.state.internal_account.username, kind, id_, revisions)


# 给出关系类型、起点、终点及可选来源，返回新关系详情和 HTTP 201。
@router.post("/relations", status_code=201)
def create_relation(body: RelationWrite, request: Request, graph: GraphService):
    return graph.save_relation(
        request.state.internal_account.username, body.kind, body.start_id, body.end_id, body.source or None,
    )


# 用关系 ID 和旧版本提交新关系内容，返回保存后的关系详情。
@router.patch("/relations/{id_}")
def update_relation(id_: RecordId, body: RelationUpdate, request: Request, graph: GraphService):
    return graph.save_relation(
        request.state.internal_account.username, body.kind, body.start_id, body.end_id, body.source or None,
        id_=id_, revision=body.revision,
    )


# 验证关系 ID 和版本后删除该关系，成功返回空的 HTTP 204。
@router.delete("/relations/{id_}", status_code=204)
def delete_relation(id_: RecordId, revision: Revision, request: Request, graph: GraphService):
    graph.delete_relation(request.state.internal_account.username, id_, revision)


# 按 limit 返回最近的图谱新增、修改和删除记录。
@router.get("/history")
def history(graph: GraphService, limit: Limit = 30):
    return graph.history(limit)
