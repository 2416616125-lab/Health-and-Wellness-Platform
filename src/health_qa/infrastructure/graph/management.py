import json
import logging
from hashlib import sha256
from threading import Lock

from neo4j import Driver, ManagedTransaction, unit_of_work
from neo4j.exceptions import DriverError, Neo4jError

from health_qa.domain.graph_management import (
    RELATION_TYPES, GraphEditConflict, GraphEditInvalid, GraphManagementUnavailable,
    GraphRecordMissing, validate_entity_fields,
)


logger = logging.getLogger(__name__)
NODE_COLUMNS = "elementId(n) AS id, properties(n) AS fields"
RELATION_COLUMNS = """
    elementId(r) AS id, type(r) AS kind, properties(r) AS fields,
    {id: elementId(a), kind: head(labels(a)), name: a.name} AS start,
    {id: elementId(b), kind: head(labels(b)), name: b.name} AS end
"""


# 用稳定的键顺序序列化数据，返回保留中文的 JSON 文本。
def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


# 从记录序列化结果计算 SHA-256，返回用于防止并发覆盖的版本号。
def _version(record: dict) -> str:
    return sha256(_json(record).encode()).hexdigest()


# 比较记录当前版本和提交版本。不同时抛编辑冲突，相同时无返回值。
def _require_revision(record: dict, expected: str) -> None:
    if _version(record) != expected:
        raise GraphEditConflict("记录已被修改，请重新打开后再试。")


# 返回补充了实体类型和版本号的节点详情，供接口直接展示。
def _entity_view(kind: str, record: dict) -> dict:
    return {**record, "kind": kind, "revision": _version(record)}


# 返回附有版本及可编辑、可删除标记的关系详情。
def _relationship_view(record: dict) -> dict:
    rule = RELATION_TYPES.get(record["kind"])
    editable = rule is not None and (rule.start, rule.end) == (record["start"]["kind"], record["end"]["kind"])
    legacy_status = record["kind"] == "drugs_of" and record["end"]["kind"] == "ProducerDataStatus"
    return {**record, "revision": _version(record), "editable": editable, "removable": editable or legacy_status}


class Neo4jGraphManagement:
    # 注入图谱读写驱动和数据库名。写入驱动可为空。
    def __init__(self, reader: Driver, writer: Driver | None, database: str):
        self.reader = reader
        self.writer = writer
        self.database = database
        self._writer_lock = Lock()

    # 根据操作选择读或写事务，返回回调结果，并把驱动错误转成管理异常。
    def _run(self, operation, *, write=False):
        driver = self.writer if write else self.reader
        if driver is None:
            raise GraphManagementUnavailable("图谱写入账号未配置，当前仅可查看。")
        try:
            with driver.session(database=self.database) as session:
                execute = session.execute_write if write else session.execute_read
                return execute(unit_of_work(timeout=6)(operation))
        except (DriverError, Neo4jError) as error:
            if getattr(error, "code", "") == "Neo.ClientError.Schema.ConstraintValidationFailed":
                raise GraphEditConflict("数据有重复或仍有关联，请刷新后核对。") from error
            logger.warning("Graph management request failed (%s)", type(error).__name__)
            raise GraphManagementUnavailable("知识图谱暂不可用，请检查连接和管理账号权限。") from error

    # 执行改动并在同一事务中保存操作者和目标，返回写入结果。
    def _write(self, actor: str, action: str, change):
        # 调用具体改动回调，写图谱审计事件后返回改动产生的数据。
        def transaction(tx):
            # Serialize management writes before comparing versions and checking duplicates.
            tx.run("""
                MERGE (lock:_GraphManagementLock {name: 'management'})
                SET lock.revision = coalesce(lock.revision, 0) + 1
                """).consume()
            result, target = change(tx)
            tx.run("""
                CREATE (:_GraphManagementEvent {
                    timestamp: toString(datetime()), actor: $actor, action: $action, target: $target
                })
                """, actor=actor, action=action, target=target).consume()
            return result

        with self._writer_lock:
            return self._run(transaction, write=True)

    # 按类型及名称查询分页，返回 items、总数和是否还有下一页。
    def list_entities(self, kind: str, query: str, offset: int, limit: int) -> dict:
        match = f"MATCH (n:{kind}) WHERE n.name IS NOT NULL AND toLower(n.name) CONTAINS toLower($needle)"

        # 在同一读事务里取分页记录和总数，返回分页数据。
        def read(tx):
            total = tx.run(f"{match} RETURN count(n) AS total", needle=query).single(strict=True)["total"]
            rows = tx.run(f"""
                {match}
                RETURN elementId(n) AS id, n.name AS name
                ORDER BY n.name, id SKIP $offset LIMIT $limit
                """, needle=query, offset=offset, limit=limit).data()
            return {"items": rows, "total": total, "has_more": offset + limit < total}

        return self._run(read)

    # 用实体类型及内部 ID 读取原始记录字典。查不到时抛出记录缺失。
    @staticmethod
    def _get_entity(tx: ManagedTransaction, kind: str, id_: str) -> dict:
        row = tx.run(f"""
            MATCH (n:{kind}) WHERE elementId(n) = $id
            RETURN {NODE_COLUMNS}
            """, id=id_).single()
        if row is None:
            raise GraphRecordMissing("此图谱实体已不存在。")
        return row.data()

    # 读出单条节点并增加类型、版本号后返回。
    def entity(self, kind: str, id_: str) -> dict:
        return self._run(lambda tx: _entity_view(kind, self._get_entity(tx, kind, id_)))

    # 按实体、关系类型和分页参数查询相连记录，返回端点、总量和筛选项。
    def relations(self, kind: str, id_: str, offset: int, limit: int, relation_type: str = "") -> dict:
        match = f"""
            MATCH (n:{kind}) WHERE elementId(n) = $id
            MATCH (n)-[r]-()
        """

        # 在当前事务取关系分页及可选类型，返回带版本信息的关系视图。
        def read(tx):
            self._get_entity(tx, kind, id_)
            types = tx.run(f"""
                {match}
                RETURN type(r) AS kind, count(DISTINCT r) AS total ORDER BY kind
                """, id=id_).data()
            total = sum(row["total"] for row in types if not relation_type or row["kind"] == relation_type)
            rows = tx.run(f"""
                {match}
                WHERE $relation_type = '' OR type(r) = $relation_type
                WITH DISTINCT r
                WITH r, startNode(r) AS a, endNode(r) AS b
                RETURN {RELATION_COLUMNS}
                ORDER BY kind, start.name, end.name, id SKIP $offset LIMIT $limit
                """, id=id_, offset=offset, limit=limit, relation_type=relation_type).data()
            return {"items": [_relationship_view(row) for row in rows], "total": total,
                    "types": types, "has_more": offset + limit < total}

        return self._run(read)

    # 查找是否存在同类型同名节点，可排除正在编辑的节点。同名时抛冲突。
    @staticmethod
    def _check_name(tx, kind, name, excluded=None):
        duplicate = tx.run(f"""
            MATCH (n:{kind} {{name: $name}})
            WHERE $excluded IS NULL OR elementId(n) <> $excluded
            RETURN 1 LIMIT 1
            """, name=name, excluded=excluded).single()
        if duplicate:
            raise GraphEditConflict("当前类型已存在同名实体。请先搜索并核对。")

    # 验证字段后保存新实体和审计记录，返回新节点及版本。
    def create_entity(self, actor: str, kind: str, name: str, fields: dict) -> dict:
        validate_entity_fields(kind, fields)

        # 在写事务中确保名称唯一并新建节点，返回节点视图和日志目标描述。
        def change(tx):
            self._check_name(tx, kind, name)
            row = tx.run(f"CREATE (n:{kind}) SET n = $fields RETURN {NODE_COLUMNS}",
                         fields={**fields, "name": name}).single(strict=True).data()
            return _entity_view(kind, row), f"{kind} · {name}"

        return self._write(actor, "新增实体", change)

    # 验证字段和当前版本后修改实体，返回更新后的节点视图。
    def update_entity(self, actor: str, kind: str, id_: str, revision: str, name: str, fields: dict) -> dict:
        validate_entity_fields(kind, fields)

        # 在事务中读取旧节点并核对版本、名称，返回修改后的记录与日志目标。
        def change(tx):
            current = self._get_entity(tx, kind, id_)
            _require_revision(current, revision)
            previous_name = current["fields"]["name"]
            if name != previous_name:
                self._check_name(tx, kind, name, id_)
            row = tx.run(f"""
                MATCH (n:{kind}) WHERE elementId(n) = $id
                SET n += $fields RETURN {NODE_COLUMNS}
                """, id=id_, fields={**fields, "name": name}).single(strict=True).data()
            target = f"{kind} · {previous_name}" + (f" → {name}" if name != previous_name else "")
            return _entity_view(kind, row), target

        return self._write(actor, "修改实体", change)

    # 验证版本及删除条件后删除节点，并记录操作，无返回值。
    def delete_entity(self, actor: str, kind: str, id_: str, revision: str) -> None:
        # 检查当前版本和是否仍有相连关系。删除成功返回空业务结果和审计目标。
        def change(tx):
            current = self._get_entity(tx, kind, id_)
            _require_revision(current, revision)
            deleted = tx.run(f"""
                MATCH (n:{kind}) WHERE elementId(n) = $id AND NOT EXISTS {{ (n)--() }}
                DELETE n
                """, id=id_).consume().counters.nodes_deleted
            if not deleted:
                raise GraphEditConflict("此实体仍有关联，请先解除相关关系。")
            return None, f"{kind} · {current['fields']['name']}"

        self._write(actor, "删除实体", change)

    # 按关系 ID 读取类型、端点等原始信息，返回记录字典或抛缺失异常。
    @staticmethod
    def _get_relation(tx, id_: str) -> dict:
        row = tx.run(f"""
            MATCH (a)-[r]->(b) WHERE elementId(r) = $id
            RETURN {RELATION_COLUMNS}
            """, id=id_).single()
        if row is None:
            raise GraphRecordMissing("此图谱关系已不存在。")
        return row.data()

    # 验证关系类型和端点后新建或更新，返回最新关系视图。
    def save_relation(self, actor: str, kind: str, start_id: str, end_id: str,
                      source: str | None, id_: str | None = None, revision: str | None = None) -> dict:
        rule = RELATION_TYPES[kind]
        if start_id == end_id:
            raise GraphEditInvalid("关系两端不能是同一个实体。")

        # 在写事务中核对端点类型及已有关系，有旧 ID 时还验版本，返回关系详情和审计目标。
        def change(tx):
            self._get_entity(tx, rule.start, start_id)
            self._get_entity(tx, rule.end, end_id)
            previous = None
            if id_ is not None:
                previous = self._get_relation(tx, id_)
                _require_revision(previous, revision)
                if not _relationship_view(previous)["editable"] or previous["start"]["id"] != start_id:
                    raise GraphEditInvalid("该关系不支持修改，或起点与当前实体不符。")
            same_link = previous and previous["kind"] == kind and previous["end"]["id"] == end_id
            if same_link:
                row = tx.run(f"""
                    MATCH (a)-[r]->(b) WHERE elementId(r) = $id
                    SET r.reference = $source RETURN {RELATION_COLUMNS}
                    """, id=id_, source=source).single(strict=True).data()
            else:
                duplicate = tx.run(f"""
                    MATCH (a:{rule.start})-[r:{kind}]->(b:{rule.end})
                    WHERE elementId(a) = $start AND elementId(b) = $end
                    RETURN 1 LIMIT 1
                    """, start=start_id, end=end_id).single()
                if duplicate:
                    raise GraphEditConflict("这两个实体之间已存在同类型关系。")
                if kind == "drugs_of" and not source:
                    raise GraphEditInvalid("新增或更换厂商关系时，请填写可核对的来源。")
                row = tx.run(f"""
                    MATCH (a:{rule.start}), (b:{rule.end})
                    WHERE elementId(a) = $start AND elementId(b) = $end
                    CREATE (a)-[r:{kind}]->(b)
                    SET r.name = $name, r.reference = $source
                    RETURN {RELATION_COLUMNS}
                    """, start=start_id, end=end_id, name=rule.label, source=source).single(strict=True).data()
                if previous:
                    tx.run("MATCH ()-[r]->() WHERE elementId(r) = $id DELETE r", id=id_).consume()
            target = f"{row['start']['name']} · {kind} · {row['end']['name']}"
            if previous and not same_link:
                target = f"{previous['kind']} · {previous['end']['name']} → {target}"
            return _relationship_view(row), target

        return self._write(actor, "修改关系" if id_ else "新增关系", change)

    # 使用单个关系编号和版本委托删除，不返回业务数据。
    def delete_relation(self, actor: str, id_: str, revision: str) -> None:
        self._remove_relations(actor, "删除关系", {id_: revision})

    # 只批量删除属于指定实体的关系，成功无返回值。
    def delete_relations(self, actor: str, kind: str, id_: str, revisions: dict[str, str]) -> None:
        self._remove_relations(actor, "批量删除关系", revisions, entity=(kind, id_))

    # 组织单条或批量删除事务并写入操作记录，无返回值。
    def _remove_relations(self, actor: str, action: str, revisions: dict[str, str], *,
                          entity: tuple[str, str] | None = None) -> None:
        # 先核实全部关系版本、归属和删除资格，再提交删除；返回审计用的目标描述。
        def change(tx):
            if entity is not None:
                self._get_entity(tx, *entity)
            targets = []
            for id_, revision in revisions.items():
                record = self._get_relation(tx, id_)
                _require_revision(record, revision)
                if not _relationship_view(record)["removable"]:
                    raise GraphEditInvalid("该类型的关系不支持删除。")
                if entity is not None and entity[1] not in (record["start"]["id"], record["end"]["id"]):
                    raise GraphEditInvalid("所选关系不属于当前实体。")
                targets.append(f"{record['start']['name']} · {record['kind']} · {record['end']['name']}")
            deleted = tx.run("""
                UNWIND $ids AS id
                MATCH ()-[r]->() WHERE elementId(r) = id
                DELETE r
                """, ids=list(revisions)).consume().counters.relationships_deleted
            if deleted != len(revisions):
                raise GraphEditConflict("部分关系已发生变更，请刷新后重新选择。")
            return None, "；".join(targets)

        self._write(actor, action, change)

    # 查询最近的图谱操作，返回时间、操作者、动作及目标的字典列表。
    def history(self, limit: int) -> list[dict]:
        return self._run(lambda tx: tx.run("""
            MATCH (event:_GraphManagementEvent)
            RETURN event.timestamp AS timestamp, event.actor AS actor, event.action AS action, event.target AS target
            ORDER BY event.timestamp DESC LIMIT $limit
            """, limit=limit).data())
