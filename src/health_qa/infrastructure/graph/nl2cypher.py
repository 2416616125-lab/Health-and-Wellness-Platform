import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated

from neo4j import Driver, Query, Record
from neo4j.exceptions import CypherSyntaxError, DriverError, Neo4jError
from pydantic import BaseModel, ConfigDict, StringConstraints

from health_qa.application.agents.consultation_agent import ConsultationModelUnavailable
from health_qa.domain.health_graph import HealthGraphLookupUnavailable


logger = logging.getLogger(__name__)
QueryParameters = dict[str, str | int | list[str]]

ENTITY_LABELS = "Disease Symptom Drug Food Check Department"
SCHEMA = """【节点、方向与属性】
- 各节点通过 name 标识。以下关系均为有向。
- 疾病与症状、并发症：Disease -[:has_symptom]-> Symptom，Disease -[:acompany_with]-> Disease。
- 疾病与药品、食品：Disease -[:command_drug|recommand_drug]-> Drug，Disease -[:do_eat|no_eat]-> Food。
- 疾病与检查、科室：Disease -[:need_check]-> Check，Disease -[:belongs_to]-> Department。
- 药品与厂商：Drug -[:drugs_of]-> Producer 或 ProducerDataStatus。关系属性 status='candidate' 表示候选简称，ProducerDataStatus 是状态节点。
- Disease 属性有 desc、cause、prevent、easy_get、cure_way、cure_lasttime、cure_prob、cure_department。"""


@dataclass(frozen=True)
class QueryTask:
    goal: str
    columns: str
    labels: str
    relations: str = ""
    properties: str = ""
    anchor: tuple[str, str] | None = None
    literals: tuple[str, ...] = ()


# 业务契约保留中文目标、允许的模型结构和返回字段。具体的匹配、筛选及聚合语句由模型生成。
TASKS = {
    "entity_types": QueryTask(
        "- 按 $name 精确查询所有业务实体类型。用 MATCH (n:Disease|Symptom|Drug|Food|Check|Department) 约束节点。"
        "\n- 从 labels(n) 提取这些类型，去重并按字母排序。",
        "kind", ENTITY_LABELS, literals=tuple(ENTITY_LABELS.split()),
    ),
    "entity_kind": QueryTask(
        "- 精确匹配 $name 对应的 Disease 或 Symptom，分别返回小写 disease 或 symptom。"
        "\n- 疾病优先，最多一条。",
        "kind", "Disease Symptom", literals=("disease", "symptom", "Disease", "Symptom"),
    ),
    "drug_names": QueryTask("- 列出图谱中所有非空药品标准名称，去重并排序。", "name", "Drug"),
    "symptoms": QueryTask(
        "- 按 $disease 精确匹配疾病。"
        "\n- 返回非空、去重的症状名称列表，按名称排序。未命中返回零行。",
        "disease symptoms", "Disease Symptom", "has_symptom", anchor=("disease", "disease"),
    ),
    "diseases": QueryTask(
        "- 按 Symptom.name IN $symptoms 精确匹配若干症状。"
        "\n- 按症状分组，返回完整、非空、去重的疾病名称列表。"
        "\n- 应用层用完整名单求交集，严禁 LIMIT、SKIP 或切片。",
        "symptom diseases", "Disease Symptom", "has_symptom", anchor=("symptom", "symptoms"),
    ),
    "checks": QueryTask(
        "- 按 $disease 精确匹配疾病关联检查。"
        "\n- 返回非空、去重的检查名称列表。",
        "disease checks", "Disease Check", "need_check", anchor=("disease", "disease"),
    ),
    "diseases_by_check": QueryTask(
        "- 从 $check 精确反查需要该检查的疾病。"
        "\n- 逐行直接返回检查名 AS check_name、非空疾病名 AS disease。"
        "\n- 返回完整名单，由应用层按名称排序和统计。",
        "check_name disease", "Disease Check", "need_check", anchor=("check_name", "check"),
    ),
    "foods": QueryTask(
        "- 精确匹配 $disease，读取同时包含 do_eat 和 no_eat 的一跳关系模式。"
        "\n- 逐条直接投影疾病名 AS disease、食物名 AS food、type(r) AS relation。"
        "\n- 只返回带非空名称的关系，应用层会合并并判断冲突。",
        "disease food relation", "Disease Food", "do_eat no_eat", anchor=("disease", "disease"),
    ),
    "diseases_by_food": QueryTask(
        "- 按 $food 精确反查，读取同时包含 do_eat 和 no_eat 的一跳关系模式。"
        "\n- 逐条直接投影疾病名 AS disease、食物名 AS food、type(r) AS relation。"
        "\n- 只返回带非空名称的关系，应用层会合并并判断冲突。",
        "disease food relation", "Disease Food", "do_eat no_eat", anchor=("food", "food"),
    ),
    "drugs": QueryTask(
        "- 按 $disease 精确匹配，以 command_drug 和 recommand_drug 一跳查关联 Drug。"
        "\n- 逐条直接返回疾病名 AS disease、非空药名 AS drug_name，由应用层统计和截取。",
        "disease drug_name", "Disease Drug", "command_drug recommand_drug", anchor=("disease", "disease"),
    ),
    "diseases_by_drug": QueryTask(
        "- 从 $drug 精确反查 command_drug 和 recommand_drug。"
        "\n- 逐行直接返回药名 AS drug_name、非空疾病名 AS disease。"
        "\n- 返回完整名单，由应用层按名称排序和统计。",
        "drug_name disease", "Disease Drug", "command_drug recommand_drug", anchor=("drug_name", "drug"),
    ),
    "description": QueryTask(
        "- 取 $disease 对应疾病最完整的非空 desc。"
        "\n- 按文本长度降序，最多一条。",
        "disease description", "Disease", properties="desc", anchor=("disease", "disease"),
    ),
    "cause": QueryTask(
        "- 取 $disease 对应疾病最完整的非空 cause。"
        "\n- 按文本长度降序，最多一条。",
        "disease cause", "Disease", properties="cause", anchor=("disease", "disease"),
    ),
    "prevention": QueryTask(
        "- 取 $disease 对应疾病最完整的非空 prevent。"
        "\n- 按文本长度降序，最多一条。",
        "disease prevention", "Disease", properties="prevent", anchor=("disease", "disease"),
    ),
    "complications": QueryTask(
        "- 按 $disease 查出向并发症关联，排除同名与空名称。"
        "\n- 按疾病分组收集去重名称。",
        "disease complications", "Disease", "acompany_with", anchor=("disease", "disease"),
    ),
    "susceptible_groups": QueryTask(
        "- 取 $disease 对应疾病最完整的非空 easy_get。"
        "\n- 按文本长度降序，最多一条。",
        "disease groups", "Disease", properties="easy_get", anchor=("disease", "disease"),
    ),
    "treatment": QueryTask(
        "- 精确读取 $disease 的原始字段 cure_way AS methods、cure_lasttime AS duration、cure_prob AS outcome。"
        "\n- 保留 null。",
        "disease methods duration outcome", "Disease", properties="cure_way cure_lasttime cure_prob",
        anchor=("disease", "disease"),
    ),
    "departments": QueryTask(
        "- 精确匹配 $disease，OPTIONAL MATCH 科室关系。"
        "\n- 返回去重科室列表以及原始 cure_department 字段。",
        "disease departments recorded_departments", "Disease Department", "belongs_to", "cure_department",
        anchor=("disease", "disease"),
    ),
    "drugs_for_producers": QueryTask(
        "- 按 Producer.name IN $producers 精确反查 drugs_of 对应的 Drug。"
        "\n- 直接返回药名 AS drug、厂商名 AS producer、labels(p) AS producer_kinds 和 r.status AS producer_status。"
        "\n- 不筛选候选状态，排除状态节点，不做聚合。",
        "drug producer producer_kinds producer_status", "Drug Producer", "drugs_of", "status",
        anchor=("producer", "producers"),
    ),
    "producers": QueryTask(
        "- 用 Drug.name IN $drugs 批量查实际存在的 drugs_of，目标类型为 Producer 或 ProducerDataStatus。"
        "\n- 直接返回药品名 AS drug、目标名 AS producer、labels(p) AS producer_kinds、关系原始 r.status AS producer_status。"
        "\n- 保留 null 状态，不使用 CASE、过滤候选、聚合或 OPTIONAL MATCH。应用层会按状态分类。",
        "drug producer producer_kinds producer_status", "Drug Producer ProducerDataStatus", "drugs_of", "status",
        anchor=("drug", "drugs"),
    ),
}

PROMPT = f"""【任务与输出】
- 将输入的中文目标转换成 Neo4j 只读 Cypher，仅输出 JSON 对象 {{"cypher":"..."}}。

{SCHEMA}

【匹配与参数】
- 从 MATCH 开始。每个 MATCH 只有一个节点或一条有向关系，部门的缺省字段才需 OPTIONAL MATCH。
- 关系方向与名称严格按输入。并列关系类型用 -[r:do_eat|no_eat]->。必要时使用 UNWIND、WITH、WHERE、RETURN 和 ORDER BY。
- 每个节点首次出现时标明允许的业务标签，多类标签用 :A|B。已有变量可在后续 MATCH 中复用。
- 只使用输入声明的参数。精确匹配用 name: $参数、变量.name = $参数或变量.name IN $数组参数。

【只读限制与返回列】
- 禁止写入、过程调用、注释、分号、动态标签和可变长度匹配。
- 只返回要求的列，需时用 AS 声明别名。ORDER BY 使用相应别名排序。去除空白名称，集合按要求去重。
- 可用 trim、size、collect、count、coalesce、labels、type。字符串字面量仅可用空字符串及输入声明的值。

【Cypher 示例】
MATCH (d:Disease {{name: $disease}})-[:has_symptom]->(s:Symptom)
WHERE s.name IS NOT NULL AND trim(s.name) <> ''
RETURN d.name AS disease, collect(DISTINCT trim(s.name)) AS symptoms"""

_TOKENS = re.compile(r"\s+|'[^'\\\r\n]*'|\$[a-zA-Z_]\w*|[a-zA-Z_]\w*|\d+|\.\.|<>|>=|<=|[()[\]{}.,:=<>+*|!-]", re.ASCII)
_DISALLOWED = frozenset(
    "ALTER CALL CREATE CYPHER DELETE DENY DETACH DROP EXPLAIN FINISH FOREACH GRANT INSERT LOAD MERGE "
    "PROFILE REMOVE RENAME REVOKE SET SHOW START STOP TERMINATE UNION USE YIELD".split()
)
_FUNCTIONS = frozenset("trim size collect count coalesce labels type".split())
_CLAUSES = frozenset("MATCH WHERE RETURN AS WITH IN AND OR WHEN THEN ELSE END DISTINCT NOT BY UNWIND ORDER".split())
_LIST_COLUMNS = frozenset("symptoms diseases checks complications departments producer_kinds".split())
_OPTIONAL_LIST_COLUMNS = frozenset(("methods", "recorded_departments"))
_RAW_TASKS = frozenset(("drugs", "diseases_by_check", "diseases_by_drug", "foods", "diseases_by_food", "producers"))
_NAME = r"[a-zA-Z_]\w*"
_TYPES = rf"{_NAME}(?:\|{_NAME})*"
_NODE = rf"\(({_NAME})(?::({_TYPES}))?(\{{name:\${_NAME}\}})?\)"
_REL = rf"\[({_NAME})?:({_TYPES})\]"
_PATH = re.compile(rf"{_NODE}(?:(?:-{_REL}->|<-{_REL}-){_NODE})?", re.ASCII)
_MATCH_END = frozenset("WHERE RETURN WITH UNWIND OPTIONAL MATCH".split())
_RAW_COLUMNS = {TASKS[name].columns for name in _RAW_TASKS}
_ENDPOINTS = {
    "has_symptom": ("Disease", "Symptom"),
    "acompany_with": ("Disease", "Disease"),
    "command_drug": ("Disease", "Drug"),
    "recommand_drug": ("Disease", "Drug"),
    "do_eat": ("Disease", "Food"),
    "no_eat": ("Disease", "Food"),
    "need_check": ("Disease", "Check"),
    "belongs_to": ("Disease", "Department"),
    "drugs_of": ("Drug", "Producer"),
}


# 原始事实查询必须从匹配的节点和关系直接取字段，不能由模型推断厂商状态或关系类型。
def _validate_raw_projection(tokens: list[str], roles: dict[str, str], relation: str | None, task: QueryTask) -> None:
    upper = [token.upper() for token in tokens]
    if set(upper) & {"CASE", "WITH", "UNWIND", "OPTIONAL"}:
        raise ValueError("Expected a direct projection of graph facts")
    allowed = {}
    if task.columns == TASKS["producers"].columns:
        producer = roles["Producer"]
        allowed = {
            "drug": roles["Drug"] + ".name",
            "producer": producer + ".name",
            "producer_kinds": f"labels({producer})",
            "producer_status": f"{relation}.status",
        }
        if tokens[:upper.index("RETURN")].count("status"):
            raise ValueError("Producer status must be returned without filtering")
    else:
        allowed = {"disease": roles["Disease"] + ".name"}
        if roles.get("Drug"):
            allowed["drug_name"] = roles["Drug"] + ".name"
        elif roles.get("Check"):
            allowed["check_name"] = roles["Check"] + ".name"
        else:
            allowed.update(food=roles["Food"] + ".name", relation=f"type({relation})")
    start = upper.index("RETURN") + 1
    stop = upper.index("ORDER", start) if "ORDER" in upper[start:] else len(tokens)
    if upper[start] == "DISTINCT":
        start += 1
    returned = re.split(r"\s*,\s*", " ".join(tokens[start:stop]))
    seen = set()
    for item in returned:
        expression, separator, alias = item.lower().rpartition(" as ")
        expected = allowed.get(alias, "").lower()
        if not separator or not expected or expression.replace(" ", "") not in (
            expected, f"trim({expected})" if expected.endswith(".name") else expected,
        ):
            raise ValueError("Expected a direct graph field")
        seen.add(alias)
    if seen != set(allowed):
        raise ValueError("Missing required graph field")


class CypherDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cypher: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2500)]


# 检查每个词元和参数名。语法与最终返回列另外交给 Neo4j EXPLAIN 核验。
def validate_cypher(statement: str, task: QueryTask, parameters: QueryParameters) -> None:
    tokens = []
    cursor = 0
    for token in _TOKENS.finditer(statement):
        if token.start() != cursor:
            raise ValueError("Unsupported Cypher syntax")
        cursor = token.end()
        if not token[0].isspace():
            tokens.append(token[0])
    if cursor != len(statement) or not tokens or tokens[0].upper() != "MATCH":
        raise ValueError("Expected a single MATCH query")
    words = {token.upper() for token in tokens}
    if "RETURN" not in words or _DISALLOWED & words:
        raise ValueError("Unsupported Cypher clause")
    if {token[1:] for token in tokens if token.startswith("$")} != parameters.keys():
        raise ValueError("Unexpected Cypher parameters")
    names = set(task.labels.split()) | set(task.relations.split())
    properties = {"name", *task.properties.split()}
    labelled: dict[str, set[str]] = {}
    roles = {}
    observed_relations = set()
    relationship = None
    for index, token in enumerate(tokens):
        previous = tokens[index - 1] if index else ""
        following = tokens[index + 1] if index + 1 < len(tokens) else ""
        if token.startswith("'") and token[1:-1] not in ("", *task.literals):
            raise ValueError("Use parameter bindings for values")
        if token in (":", "|") and following not in names and not (
            token == ":" and previous == "name" and following.startswith("$")
        ):
            raise ValueError("Unsupported graph label or relationship")
        if token == "." and following not in properties:
            raise ValueError("Unsupported graph property")
        if token == "[" and following.startswith("$"):
            raise ValueError("Dynamic property access is disabled")
        if token.upper() == "MATCH":
            stop = next((end for end in range(index + 1, len(tokens)) if tokens[end].upper() in _MATCH_END), len(tokens))
            path = _PATH.fullmatch("".join(tokens[index + 1:stop]))
            if path is None:
                raise ValueError("Expected one labelled node or one typed, directed relationship")
            start, start_labels, _, forward, forward_types, reverse, reverse_types, end, end_labels, _ = path.groups()
            for variable, labels in ((start, start_labels), (end, end_labels)):
                if variable and not labels and variable not in labelled:
                    raise ValueError("Graph nodes must have business labels")
                if labels:
                    node_labels = set(labels.split("|"))
                    if not node_labels <= set(task.labels.split()):
                        raise ValueError("Unsupported node type")
                    labelled[variable] = node_labels
                    roles.update((label, variable) for label in labels.split("|"))
            if types := forward_types or reverse_types:
                source, target = (start, end) if forward_types else (end, start)
                for kind in types.split("|"):
                    if kind not in task.relations.split():
                        raise ValueError("Unsupported graph relation")
                    first, last = _ENDPOINTS[kind]
                    if first not in labelled[source] or last not in labelled[target]:
                        raise ValueError("Unexpected relationship direction")
                    if kind == "acompany_with":
                        outgoing = re.search(rf"\( {source} : Disease \{{ name : \$disease \}} \)", " ".join(tokens))
                        filtered = re.search(rf"\b{source} \. name = \$disease\b", " ".join(tokens))
                        if not (outgoing or filtered):
                            raise ValueError("Complications require the source disease")
                    observed_relations.add(kind)
                relationship = forward or reverse
        if token == "*" and [part.lower() for part in tokens[max(0, index - 2):index + 2]] != ["count", "(", "*", ")"]:
            raise ValueError("Unbounded matching and wildcards are disabled")
        if following == "(" and token[0].isalpha() and token.lower() not in _FUNCTIONS and token.upper() not in _CLAUSES:
            raise ValueError("Unsupported Cypher function")
    if set(task.relations.split()) != observed_relations:
        raise ValueError("Missing required graph relationship")
    if not set(task.labels.split()) <= roles.keys():
        raise ValueError("Missing required graph label")
    if task.properties and not set(task.properties.split()) <= set(tokens):
        raise ValueError("Missing required graph property")
    if (task.columns == "symptom diseases" or task.columns in _RAW_COLUMNS) and words & {"LIMIT", "SKIP", ".."}:
        raise ValueError("This task requires complete sets")
    if task.columns in _RAW_COLUMNS:
        if sum(token.upper() == "MATCH" for token in tokens) != 1:
            raise ValueError("Expected a single relationship match")
        _validate_raw_projection(tokens, roles, relationship, task)
    if task.anchor:
        parameter = "$" + task.anchor[1]
        if not any(first == "name" and operator.upper() in {":", "=", "IN"} and value == parameter
                   for first, operator, value in zip(tokens, tokens[1:], tokens[2:])):
            raise ValueError("Missing exact entity match")


# 结果契约保证后续证据组装只接收明确的字段类型，并核对返回对象属于真实输入。
def _validate_rows(rows: list[Record], task: QueryTask, parameters: QueryParameters) -> None:
    for row in rows:
        for column in task.columns.split():
            value = row[column]
            if column in _LIST_COLUMNS or (column in _OPTIONAL_LIST_COLUMNS and isinstance(value, list)):
                valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
            else:
                valid = isinstance(value, str) or (value is None and column in {
                    "methods", "recorded_departments", "duration", "outcome", "producer_status",
                })
            if not valid:
                raise ValueError("Unexpected Cypher result type")
        if task.anchor:
            column, parameter = task.anchor
            anchors = parameters[parameter]
            allowed = anchors if isinstance(anchors, list) else [anchors]
            if row[column] not in allowed:
                raise ValueError("Cypher returned an unrelated entity")


# 厂商状态、饮食冲突和药品总数由程序按原始行计算，列表排序也统一在本地完成。
def _business_rows(name: str, records: list[Record], parameters: QueryParameters) -> list[dict]:
    rows = [dict(record) for record in records]
    if not rows:
        return rows
    if name == "drugs":
        drugs = sorted({row["drug_name"].strip() for row in rows if row["drug_name"].strip()})
        return [{"disease": parameters["disease"], "drugs": drugs[:parameters["limit"]], "total": len(drugs)}] if drugs else []
    if name in ("diseases_by_check", "diseases_by_drug"):
        column, parameter = TASKS[name].anchor
        diseases = sorted({row["disease"].strip() for row in rows if row["disease"].strip()})
        return [{column: parameters[parameter], "diseases": diseases, "total": len(diseases)}] if diseases else []
    if name == "producers":
        producers = {}
        for row in rows:
            item = producers.setdefault(row["drug"], {"drug": row["drug"], "producers": set(), "candidates": set()})
            producer = row["producer"].strip()
            if "Producer" in row["producer_kinds"] and producer and producer != "资料不足":
                item["candidates" if row["producer_status"] == "candidate" else "producers"].add(producer)
        rows = list(producers.values())
    if name in ("foods", "diseases_by_food"):
        field = "food" if name == "foods" else "disease"
        relations = {}
        for row in rows:
            if row["relation"] not in {"do_eat", "no_eat"}:
                raise ValueError("Unexpected food relation")
            if value := row[field].strip():
                relations.setdefault(value, set()).add(row["relation"])
        matching = {item: rel for item, rel in relations.items() if parameters["relation"] in rel}
        if not matching:
            return []
        values = sorted(item for item, kinds in matching.items() if len(kinds) == 1)
        result = {"conflict_count": len(matching) - len(values)}
        if name == "foods":
            return [{**result, "disease": parameters["disease"], "foods": values}]
        return [{**result, "food": parameters["food"], "diseases": values, "total": len(values)}]
    for row in rows:
        for key, value in row.items():
            if key in _LIST_COLUMNS | {"producers", "candidates"}:
                row[key] = sorted(set(value))
    return rows


class NL2CypherReader:
    # 初始化模型和只读查询入口。缓存的是已验证的语句，每次仍绑定实际参数重新查库。
    def __init__(self, driver: Driver, database: str, request_json: Callable[[str, str], str]):
        self.driver = driver
        self.database = database
        self.request_json = request_json
        self._statement = lru_cache(maxsize=len(TASKS))(self._compile)

    # 只把业务目标、结构、参数名和类型传给模型。实际疾病名、症状和药名不参与语句生成。
    def _compile(self, name: str, bindings: tuple[tuple[str, str], ...]) -> str:
        task = TASKS[name]
        payload = {
            "目标": task.goal, "标签": task.labels, "关系": task.relations,
            "属性": f"name {task.properties}".strip(), "参数及类型": dict(bindings),
            "返回列": task.columns.split(), "可用字符串字面量": list(task.literals),
        }
        examples = {"str": "示例", "list": ["示例"], "int": 10}
        parameters = {key: examples[kind] for key, kind in bindings}
        for attempt in range(2):
            try:
                statement = CypherDraft.model_validate_json(
                    self.request_json(PROMPT, json.dumps(payload, ensure_ascii=False)),
                ).cypher
                validate_cypher(statement, task, parameters)
                _, summary, columns = self._execute("EXPLAIN " + statement, parameters)
                if summary.query_type != "r" or set(columns) != set(task.columns.split()):
                    raise ValueError("Cypher is not a compatible read query")
                logger.info("NL2Cypher compiled task=%s", name)
                return statement
            except (ValueError, CypherSyntaxError):
                if attempt:
                    raise
                payload["修正要求"] = ("【重新生成】\n- 上次未通过只读、参数、语法或返回列核验。"
                                   "\n- 逐项核对这些约束，严格按输入结构重新生成。")
        raise AssertionError("Cypher compilation did not complete")

    # 执行已通过验证的模型语句并检查返回结果。失败时交给咨询 Agent 的现有降级逻辑。
    def query(self, name: str, parameters: QueryParameters) -> list[dict]:
        try:
            cypher_parameters = {key: value for key, value in parameters.items() if key not in {"limit", "relation"}}
            bindings = tuple((key, type(value).__name__) for key, value in sorted(cypher_parameters.items()))
            statement = self._statement(name, bindings)
            rows, _, _ = self._execute(statement, cypher_parameters)
            _validate_rows(rows, TASKS[name], cypher_parameters)
            return _business_rows(name, rows, parameters)
        except (ValueError, DriverError, Neo4jError, ConsultationModelUnavailable) as error:
            logger.warning("NL2Cypher lookup failed task=%s error=%s", name, type(error).__name__)
            raise HealthGraphLookupUnavailable from error

    # 驱动始终连接配置的数据库、使用读路由，并对规划和正式读查询同时设置超时。
    def _execute(self, statement: str, parameters: QueryParameters):
        return self.driver.execute_query(
            Query(statement, timeout=3), parameters_=parameters, database_=self.database, routing_="r",
        )
