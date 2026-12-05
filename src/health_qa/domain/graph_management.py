from dataclasses import dataclass


ENTITY_NAMES = {
    "Disease": "疾病",
    "Symptom": "症状",
    "Drug": "药品",
    "Food": "食物",
    "Check": "检查项目",
    "Department": "科室",
    "Producer": "厂商",
}
DISEASE_FIELDS = {
    "desc": ("简介", "text"),
    "cause": ("病因", "text"),
    "prevent": ("预防", "text"),
    "easy_get": ("易感人群", "text"),
    "cure_lasttime": ("治疗周期", "text"),
    "cure_prob": ("治愈相关记录", "text"),
    "cure_way": ("治疗方式", "lines"),
    "cure_department": ("原始科室记录", "lines"),
}


@dataclass(frozen=True)
class RelationType:
    label: str
    start: str
    end: str


RELATION_TYPES = {
    "has_symptom": RelationType("关联症状", "Disease", "Symptom"),
    "need_check": RelationType("相关检查", "Disease", "Check"),
    "acompany_with": RelationType("并发症", "Disease", "Disease"),
    "belongs_to": RelationType("所属科室", "Disease", "Department"),
    "recommand_eat": RelationType("推荐食谱", "Disease", "Food"),
    "do_eat": RelationType("适宜食物", "Disease", "Food"),
    "no_eat": RelationType("应避免的食物", "Disease", "Food"),
    "recommand_drug": RelationType("推荐药品", "Disease", "Drug"),
    "command_drug": RelationType("常用药品", "Disease", "Drug"),
    "drugs_of": RelationType("药品厂商", "Drug", "Producer"),
}


class GraphRecordMissing(LookupError):
    pass


class GraphEditConflict(RuntimeError):
    pass


class GraphEditInvalid(ValueError):
    pass


class GraphManagementUnavailable(RuntimeError):
    pass


# 按实体类型返回字段名、显示名及输入格式的映射。无可编辑字段时为空字典。
def editable_fields(kind: str) -> dict:
    return DISEASE_FIELDS if kind == "Disease" else {}


# 汇总可维护的实体、字段和关系方向，返回可发送给工作台的结构说明。
def management_schema() -> dict:
    return {
        "entities": [
            {"kind": kind, "label": label, "fields": [
                {"key": key, "label": title, "format": format_}
                for key, (title, format_) in editable_fields(kind).items()
            ]}
            for kind, label in ENTITY_NAMES.items()
        ],
        "relations": [
            {"kind": kind, "label": rule.label, "start": rule.start, "end": rule.end}
            for kind, rule in RELATION_TYPES.items()
        ],
    }


# 检查字段名、数据类型及取值范围，合法时无返回值，违规时抛图谱编辑异常。
def validate_entity_fields(kind: str, fields: dict) -> None:
    rules = editable_fields(kind)
    for key, value in fields.items():
        if key not in rules:
            raise GraphEditInvalid("包含当前节点类型不支持的字段。")
        if value is not None and (rules[key][1] == "lines") != isinstance(value, list):
            raise GraphEditInvalid(f"「{rules[key][0]}」的字段格式错误。")
