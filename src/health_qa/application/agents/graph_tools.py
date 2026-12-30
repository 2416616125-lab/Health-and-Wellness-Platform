import re
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from health_qa.application.answers import GraphEvidence, ProducerStatus
from health_qa.application.graph_qa import (
    CAUSE_QUESTION, CHECK_QUESTION, COMPLICATION_QUESTION, DEPARTMENT_QUESTION, DESCRIPTION_QUESTION,
    DISEASE_QUESTION, DRUG_QUESTION, PREVENTION_QUESTION, PRODUCER_CANDIDATE_NOTE, SUSCEPTIBILITY_QUESTION,
    UNSPECIFIED_GROUPS, UNSPECIFIED_TREATMENT, graph_text_excerpt,
)
from health_qa.domain.health_graph import HealthGraphLookup, HealthGraphLookupUnavailable


EntityName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
GRAPH_TOOL_PREVIEW = 10
NAME_BOUNDARY = re.compile(
    r"[\s，。！？；、：,.!?;:「」『』“”\"]+"
    r"|请问|帮我查(?:一下)?|先查|再查|关联|对应|有什么|有哪些|是什么|以及|或者"
)
Operation = Literal[
    "description", "symptoms", "cause", "prevention", "duration", "treatment", "outcome",
    "susceptible_groups", "complications", "suitable_foods", "avoid_foods", "diseases_for_suitable_food",
    "diseases_for_avoid_food", "related_drugs", "diseases_for_drug", "checks", "diseases_for_check",
    "departments", "producers",
]

GRAPH_GUIDE = """【图谱实体与名称】
- 本地 Neo4j 按 name 查询。Disease 表示疾病，Symptom 表示症状，Drug 表示药品，Food 表示食品，Check 表示检查，Department 表示科室，Producer 表示厂商。
- ProducerDataStatus 只记录厂商资料状态，不能当成厂商。
- 高血压、糖尿病是疾病，头晕是症状，黄连上清片是药品，心内科是科室。
- 传入原话里的完整实体名。对象类型不明确时用 resolve_health_entity 核对，药品别名可用 resolve_product_name。

【图谱关系与可用操作】
- 只使用以下直查、反查和字段操作。
- Disease → Symptom (has_symptom) 查疾病症状用 symptoms，按症状反查关联疾病用 lookup_symptom_diseases。
- Disease → Disease (acompany_with) 查并发症用 complications。
- Disease → Drug (command_drug/recommand_drug) 用 related_drugs，Drug → Disease 反查用 diseases_for_drug。
- Disease → Food (do_eat/no_eat) 用 suitable_foods/avoid_foods，反查用 diseases_for_suitable_food/diseases_for_avoid_food。保留宜吃、忌吃及冲突标记的区别。库里另有 recommand_eat，当前咨询工具未开放这条边。
- Disease → Check (need_check) 用 checks，按检查反查疾病用 diseases_for_check。
- Disease → Department (belongs_to) 用 departments，也可读疾病字段 cure_department。
- Drug → Producer/ProducerDataStatus (drugs_of) 用 producers。保留厂商候选简称与资料不足的限制。
- 沿已查厂商反查其他 Drug 时，关系方向相反，依赖计划 graph_steps 用 other_drugs_for_producers。

【疾病属性与操作】
- 简介 desc、病因 cause、预防 prevent 分别用 description、cause、prevention。
- 易感人群 easy_get 用 susceptible_groups。
- 治疗方式 cure_way、治疗周期 cure_lasttime、治愈资料 cure_prob 分别用 treatment、duration、outcome。

【来源选择与多跳】
- 输入实体和关系或字段已明确时可单跳直查，如查询某疾病的症状。图谱只给出库内关联。
- 药品不良反应、相互作用、成分、风险比较、指南和研究结论查库内文献。开放式研究或护理问题可直接查文献。
- 已发布 FAQ 可用于范围匹配的常见问答。当前来源无结果时可换合适来源继续查同一主题。
- 问题包含独立的结构化事实与研究问题时，可分别查图谱和文献。
- 后续问题的对象由前一步决定时，先取真实候选，再选择下一工具并使用回执。例如按疾病查关联药品后查这些药的厂商，或按疾病查并发症后查这些疾病的护理。
- 比较某疾病的关联用药中哪种不良反应更少时，先用疾病与关联条件取得候选 Drug，再按真实药名查比较文献。用户无需提供单个药品名或包装编号。"""


# 在原句中寻找包含已查询短名称的完整提及，供空结果时复查。无合适提及时返回 None。
def longer_name_in_question(question: str, searched_name: str) -> str | None:
    mentions = {part for part in NAME_BOUNDARY.split(question) if searched_name in part}
    if len(mentions) != 1:
        return None
    (mention,) = mentions
    if 0 < len(mention) - len(searched_name) <= 8 and len(mention) <= 100:
        return mention
    return None


class GraphQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity: EntityName = Field(description="优先填写用户原文中的完整实体名称，保留名称内的限定词、别称或型号。")
    operation: Operation = Field(description="按用户要求选择关系方向及资料字段。")


_DRUG_INQUIRY = r"(?:一般|通常|常)?(?:要|该|应该|需要)?(?:吃|用|服用)(?:什么|哪些|哪种)(?:药品|药物|药)[呢吗]?"
_DISEASE_DRUG_INQUIRY = re.compile(rf"(?P<disease>[\w·（）()\-]+?)\s*{_DRUG_INQUIRY}")
_DISEASE_QUESTIONS: tuple[tuple[re.Pattern, Operation], ...] = (
    (DISEASE_QUESTION, "symptoms"), (CHECK_QUESTION, "checks"), (COMPLICATION_QUESTION, "complications"),
    (DEPARTMENT_QUESTION, "departments"), (DRUG_QUESTION, "related_drugs"), (_DISEASE_DRUG_INQUIRY, "related_drugs"),
    (DESCRIPTION_QUESTION, "description"), (CAUSE_QUESTION, "cause"), (PREVENTION_QUESTION, "prevention"),
    (SUSCEPTIBILITY_QUESTION, "susceptible_groups"),
)


# 仅供模型无可执行答复时恢复明确的疾病直查。缺省对象可沿用紧邻子问里的原名。
def explicit_disease_queries(question: str) -> list[tuple[str, GraphQuery | None]]:
    def parse(part: str) -> GraphQuery | None:
        for pattern, operation in _DISEASE_QUESTIONS:
            if match := pattern.fullmatch(part):
                names = match.groupdict()
                name = names.get("disease") or names.get("prefix_disease")
                if name and len(name) <= 100:
                    return GraphQuery(entity=name, operation=operation)
        return None

    previous = None
    queries = []
    for fragment in re.split(r"[。！？!?；;\n]+", question):
        part = fragment.strip()
        if not part:
            continue
        if re.fullmatch(_DRUG_INQUIRY, part):
            query = GraphQuery(entity=previous, operation="related_drugs") if previous else None
        else:
            query = parse(part)
        if query is None and previous:
            inherited = parse(previous + part)
            if inherited and inherited.entity == previous:
                query = inherited
        queries.append((part, query))
        previous = query.entity if query else None
    return queries


@dataclass(frozen=True)
class GraphRecord:
    entity: str
    relation: str
    values: tuple[str, ...]
    total: int
    note: str | None = None
    producer_status: ProducerStatus | None = None


@dataclass(frozen=True)
class LookupField:
    method: str
    entity_field: str
    value_field: str
    relation: str
    label: str
    preference: Literal["suitable", "avoid"] | None = None


LOOKUP_FIELDS: dict[Operation, LookupField] = {
    "description": LookupField("find_description", "disease", "description", "desc", "基本介绍"),
    "symptoms": LookupField("find_symptoms", "disease", "symptoms", "has_symptom", "关联症状记录"),
    "cause": LookupField("find_cause", "disease", "cause", "cause", "病因资料"),
    "prevention": LookupField("find_prevention", "disease", "prevention", "prevent", "预防资料"),
    "duration": LookupField("find_treatment", "disease", "duration", "cure_lasttime", "治疗周期资料"),
    "treatment": LookupField("find_treatment", "disease", "methods", "cure_way", "治疗方式记录"),
    "outcome": LookupField("find_treatment", "disease", "outcome", "cure_prob", "治愈相关资料"),
    "susceptible_groups": LookupField("find_susceptible_groups", "disease", "groups", "easy_get", "易感人群资料"),
    "complications": LookupField("find_complications", "disease", "complications", "acompany_with", "并发症记录"),
    "suitable_foods": LookupField("find_foods", "disease", "foods", "do_eat", "适宜食物记录", "suitable"),
    "avoid_foods": LookupField("find_foods", "disease", "foods", "no_eat", "应避免的食物记录", "avoid"),
    "diseases_for_suitable_food": LookupField("find_diseases_by_food", "food", "diseases", "do_eat (反查)", "适宜食用的疾病记录", "suitable"),
    "diseases_for_avoid_food": LookupField("find_diseases_by_food", "food", "diseases", "no_eat (反查)", "应避免食用的疾病记录", "avoid"),
    "related_drugs": LookupField("find_drugs", "disease", "drugs", "command_drug | recommand_drug", "关联药品"),
    "diseases_for_drug": LookupField("find_diseases_by_drug", "drug", "diseases", "command_drug | recommand_drug (反查)", "关联疾病"),
    "checks": LookupField("find_checks", "disease", "checks", "need_check", "相关检查"),
    "diseases_for_check": LookupField("find_diseases_by_check", "check", "diseases", "need_check (反查)", "相关疾病"),
    "departments": LookupField("find_departments", "disease", "departments", "belongs_to / cure_department", "相关就诊科室"),
    "producers": LookupField("find_producers", "drug", "producers", "drugs_of", "生产厂商资料"),
}
GRAPH_LABELS = {field.relation: field.label for field in LOOKUP_FIELDS.values()}


# 正文简述可核对的记录，完整图谱名单与备注随引用返回。
def graph_record_summary(record: GraphEvidence) -> str:
    citation = f"[{record.id}]"
    if not record.values:
        return f"「{record.entity}」{record.note or '暂缺可核对的资料。'}{citation}"

    label = GRAPH_LABELS.get(record.relation, "相关记录")
    if record.relation == LOOKUP_FIELDS["departments"].relation and not record.note:
        return f"{record.entity}的相关就诊科室是{'、'.join(record.values)}。{citation}"
    preview = record.values[:4]
    names = "、".join(preview).rstrip("。！？")
    more = (record.total or len(record.values)) > len(preview)
    details = "可展开参考依据查看本次查到的名单。" if more else ""
    if record.relation == LOOKUP_FIELDS["diseases_for_drug"].relation:
        return (f"现有资料中，与「{record.entity}」关联的疾病包括{names}{'等' if more else ''}。{citation}"
                f"{details}具体适应证请以对应产品的药品说明书为准。")
    if record.relation == LOOKUP_FIELDS["related_drugs"].relation:
        details += "具体用药请由医生或药师结合个人情况评估。"
    if record.producer_status == "candidate":
        label = "厂商候选简称"
        details += "具体生产企业请凭批准文号或药品包装核对。"
    elif record.note:
        details += record.note
    return f"「{record.entity}」的{label}包括{names}{'等' if more else ''}。{citation}{details}"


# 执行对应的图谱方法并统一字段格式，返回一条证据记录或 None。
def lookup_graph_record(graph: HealthGraphLookup | None, entity: str, operation: Operation) -> GraphRecord | None:
    if graph is None:
        raise HealthGraphLookupUnavailable
    field = LOOKUP_FIELDS[operation]
    query = getattr(graph, field.method)
    record = query(entity, field.preference) if field.preference else query(entity)
    if record is None:
        return None

    raw = getattr(record, field.value_field)
    name = getattr(record, field.entity_field)
    entries = (raw,) if isinstance(raw, str) else raw
    values = tuple(
        text for value in entries if (text := graph_text_excerpt(value))
        and text.rstrip(" 。！？.!?") not in UNSPECIFIED_GROUPS | UNSPECIFIED_TREATMENT
        and (operation != "producers" or text not in {name, "资料不足"})
    )
    count = getattr(record, "conflict_count", 0)
    notes = []
    if count:
        notes.append(f"{count} 条饮食关联的宜吃与忌吃标记冲突，已排除。")
    if operation == "outcome" and values:
        notes.append("图谱缺少独立统计来源和适用人群，不能据此估计个人预后。")
    producer_status = None
    if operation == "producers":
        if values:
            producer_status = "recorded"
        else:
            values = record.candidate_producers
            producer_status = "candidate" if values else "missing"
            notes.append(PRODUCER_CANDIDATE_NOTE if values else "厂商资料不足，请提供具体批准文号或核对产品包装。")
    undisplayed = max(0, getattr(record, "total", len(entries)) - len(entries))
    return GraphRecord(name, field.relation, values, len(values) + undisplayed, " ".join(notes) or None, producer_status)
