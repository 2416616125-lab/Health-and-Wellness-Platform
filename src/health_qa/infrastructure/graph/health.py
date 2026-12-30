from collections.abc import Callable, Mapping, Sequence
from typing import Any

from neo4j import Driver, Query
from neo4j.exceptions import DriverError, Neo4jError

from health_qa.domain.health_graph import (
    CheckDiseases,
    DietPreference,
    DiseaseCause,
    DiseaseChecks,
    DiseaseComplications,
    DiseaseDepartments,
    DiseaseDescription,
    DiseaseDrugs,
    DiseaseFoods,
    DiseasePrevention,
    DiseaseSymptoms,
    DiseaseSusceptibility,
    DiseaseTreatment,
    DrugDiseases,
    DrugProducers,
    ProducerDrugs,
    FoodDiseases,
    HealthEntityKind,
    HealthGraphLookupUnavailable,
    SymptomDiseases,
)


FIND_SYMPTOMS = """
MATCH (d:Disease {name: $disease})-[:has_symptom]->(s:Symptom)
WHERE s.name IS NOT NULL AND trim(s.name) <> ''
WITH DISTINCT d.name AS disease, trim(s.name) AS symptom
ORDER BY symptom
RETURN disease, collect(symptom) AS symptoms
"""

FIND_ENTITY_KIND = """
RETURN CASE
    WHEN EXISTS { MATCH (:Disease {name: $name}) } THEN 'disease'
    WHEN EXISTS { MATCH (:Symptom {name: $name}) } THEN 'symptom'
    ELSE null
END AS kind
"""

FIND_ENTITY_TYPES = """
MATCH (n {name: $name})
UNWIND labels(n) AS kind
WITH DISTINCT kind
WHERE kind IN ['Disease', 'Symptom', 'Food', 'Drug', 'Check', 'Department']
RETURN kind ORDER BY kind
"""

LIST_DRUG_NAMES = """
MATCH (drug:Drug)
WHERE drug.name IS NOT NULL AND trim(drug.name) <> ''
RETURN DISTINCT drug.name AS name ORDER BY name
"""

FIND_DISEASES = """
MATCH (d:Disease)-[:has_symptom]->(s:Symptom)
WHERE s.name IN $symptoms AND d.name IS NOT NULL AND trim(d.name) <> ''
WITH DISTINCT s.name AS symptom, trim(d.name) AS disease
ORDER BY symptom, disease
RETURN symptom, collect(disease) AS diseases
"""

FIND_CHECKS = """
MATCH (d:Disease {name: $disease})-[:need_check]->(c:Check)
WHERE c.name IS NOT NULL AND trim(c.name) <> ''
WITH DISTINCT d.name AS disease, trim(c.name) AS check_name
ORDER BY check_name
RETURN disease, collect(check_name) AS checks
"""

FIND_DISEASES_BY_CHECK = """
MATCH (d:Disease)-[:need_check]->(c:Check {name: $check})
WHERE d.name IS NOT NULL AND trim(d.name) <> ''
WITH DISTINCT c.name AS check_name, trim(d.name) AS disease
ORDER BY disease
RETURN check_name, collect(disease) AS diseases, count(*) AS total
"""

FIND_FOODS = """
MATCH (d:Disease {name: $disease})-[r:do_eat|no_eat]->(f:Food)
WHERE f.name IS NOT NULL AND trim(f.name) <> ''
WITH d.name AS disease, trim(f.name) AS food, collect(DISTINCT type(r)) AS relations
WHERE $relation IN relations
ORDER BY food
RETURN disease,
       collect(CASE WHEN size(relations) = 1 THEN food END) AS foods,
       count(CASE WHEN size(relations) > 1 THEN 1 END) AS conflict_count
"""

FIND_DISEASES_BY_FOOD = """
MATCH (d:Disease)-[r:do_eat|no_eat]->(f:Food {name: $food})
WHERE d.name IS NOT NULL AND trim(d.name) <> ''
WITH f.name AS food, trim(d.name) AS disease, collect(DISTINCT type(r)) AS relations
WHERE $relation IN relations
ORDER BY disease
RETURN food,
       collect(CASE WHEN size(relations) = 1 THEN disease END) AS diseases,
       count(CASE WHEN size(relations) = 1 THEN 1 END) AS total,
       count(CASE WHEN size(relations) > 1 THEN 1 END) AS conflict_count
"""

FIND_DRUGS = """
MATCH (d:Disease {name: $disease})-[:command_drug|recommand_drug]->(m:Drug)
WHERE m.name IS NOT NULL AND trim(m.name) <> ''
WITH DISTINCT d.name AS disease, trim(m.name) AS drug_name
ORDER BY drug_name
RETURN disease, collect(drug_name)[..$limit] AS drugs, count(*) AS total
"""

FIND_DISEASES_BY_DRUG = """
MATCH (d:Disease)-[:command_drug|recommand_drug]->(m:Drug {name: $drug})
WHERE d.name IS NOT NULL AND trim(d.name) <> ''
WITH DISTINCT m.name AS drug_name, trim(d.name) AS disease
ORDER BY disease
RETURN drug_name, collect(disease) AS diseases, count(*) AS total
"""

FIND_DESCRIPTION = """
MATCH (d:Disease {name: $disease})
WHERE d.desc IS NOT NULL AND trim(d.desc) <> ''
RETURN d.name AS disease, trim(d.desc) AS description
ORDER BY size(description) DESC, description
LIMIT 1
"""

FIND_CAUSE = """
MATCH (d:Disease {name: $disease})
WHERE d.cause IS NOT NULL AND trim(d.cause) <> ''
RETURN d.name AS disease, trim(d.cause) AS cause
ORDER BY size(cause) DESC, cause
LIMIT 1
"""

FIND_PREVENTION = """
MATCH (d:Disease {name: $disease})
WHERE d.prevent IS NOT NULL AND trim(d.prevent) <> ''
RETURN d.name AS disease, trim(d.prevent) AS prevention
ORDER BY size(prevention) DESC, prevention
LIMIT 1
"""

FIND_COMPLICATIONS = """
MATCH (d:Disease {name: $disease})-[:acompany_with]->(c:Disease)
WHERE c.name IS NOT NULL AND trim(c.name) <> '' AND trim(c.name) <> d.name
WITH DISTINCT d.name AS disease, trim(c.name) AS complication
ORDER BY complication
RETURN disease, collect(complication) AS complications
"""

FIND_SUSCEPTIBLE_GROUPS = """
MATCH (d:Disease {name: $disease})
WHERE d.easy_get IS NOT NULL AND trim(d.easy_get) <> ''
RETURN d.name AS disease, trim(d.easy_get) AS groups
ORDER BY size(groups) DESC, groups
LIMIT 1
"""

FIND_TREATMENT = """
MATCH (d:Disease {name: $disease})
RETURN d.name AS disease, d.cure_way AS methods,
       d.cure_lasttime AS duration, d.cure_prob AS outcome
"""

FIND_DEPARTMENTS = """
MATCH (d:Disease {name: $disease})
OPTIONAL MATCH (d)-[:belongs_to]->(department:Department)
WHERE department.name IS NOT NULL AND trim(department.name) <> ''
WITH d AS disease_node, trim(department.name) AS department_name
ORDER BY department_name
RETURN disease_node.name AS disease, collect(DISTINCT department_name) AS departments,
       disease_node.cure_department AS recorded_departments
"""

FIND_PRODUCERS = """
MATCH (m:Drug)-[r:drugs_of]->(p)
WHERE m.name IN $drugs AND (p:Producer OR p:ProducerDataStatus)
  AND p.name IS NOT NULL AND trim(p.name) <> ''
WITH DISTINCT m.name AS drug, trim(p.name) AS producer,
     p:Producer AND p.name <> '资料不足' AS named_producer, r.status = 'candidate' AS candidate
ORDER BY producer
RETURN drug,
       collect(DISTINCT CASE WHEN named_producer AND NOT coalesce(candidate, false) THEN producer END) AS producers,
       collect(DISTINCT CASE WHEN named_producer AND candidate THEN producer END) AS candidates
"""

# 只核对两个名称。此查询不会生成疾病与症状的医学关联。
RESOLVE_DISEASE_IN_SYMPTOM_PHRASE = """
OPTIONAL MATCH (exact:Disease {name: $mention})
WITH count(exact) AS exact_count WHERE exact_count = 0
UNWIND range(1, size($mention) - 1) AS pos
WITH substring($mention, 0, pos) AS disease_name, substring($mention, pos) AS symptom_name
MATCH (d:Disease {name: disease_name})
WHERE EXISTS {MATCH (:Symptom {name: symptom_name})}
RETURN DISTINCT d.name AS disease LIMIT 2
"""


FIND_DRUGS_FOR_PRODUCERS = """
MATCH (m:Drug)-[r:drugs_of]->(p:Producer)
WHERE p.name IN $producers
RETURN m.name AS drug, p.name AS producer, labels(p) AS producer_kinds, r.status AS producer_status
"""


FOOD_RELATIONS: dict[DietPreference, str] = {"suitable": "do_eat", "avoid": "no_eat"}


# 仅旧版工作流和无模型时的兼容查询使用这些固定语句。
LEGACY_QUERIES = {
    "entity_types": FIND_ENTITY_TYPES,
    "drug_names": LIST_DRUG_NAMES,
    "entity_kind": FIND_ENTITY_KIND,
    "symptoms": FIND_SYMPTOMS,
    "diseases": FIND_DISEASES,
    "checks": FIND_CHECKS,
    "diseases_by_check": FIND_DISEASES_BY_CHECK,
    "foods": FIND_FOODS,
    "diseases_by_food": FIND_DISEASES_BY_FOOD,
    "drugs": FIND_DRUGS,
    "diseases_by_drug": FIND_DISEASES_BY_DRUG,
    "description": FIND_DESCRIPTION,
    "cause": FIND_CAUSE,
    "prevention": FIND_PREVENTION,
    "complications": FIND_COMPLICATIONS,
    "susceptible_groups": FIND_SUSCEPTIBLE_GROUPS,
    "treatment": FIND_TREATMENT,
    "departments": FIND_DEPARTMENTS,
    "producers": FIND_PRODUCERS,
    "drugs_for_producers": FIND_DRUGS_FOR_PRODUCERS,
}


class Neo4jHealthGraphLookup:
    # 接收只读查询用的 Neo4j 驱动和数据库名，供各领域查询复用。
    def __init__(
        self, driver: Driver, database: str,
        *, generated_read: Callable[[str, dict[str, str | int | list[str]]], Sequence[Mapping[str, Any]]] | None = None,
    ):
        self.driver = driver
        self.database = database
        self.generated_read = generated_read

    # 按精确名称查询，返回 Neo4j 命中的实体类型元组。
    def find_entity_types(self, name: str) -> tuple[str, ...]:
        return tuple(record["kind"] for record in self._query("entity_types", {"name": name}))

    # 从图谱返回规范药品名称元组，供名称解析使用。
    def list_drug_names(self) -> tuple[str, ...]:
        return tuple(record["name"] for record in self._query("drug_names", {}))

    # 返回当前查询判定的实体类型，查不到时返回 None。
    def find_entity_kind(self, name: str) -> HealthEntityKind | None:
        records = self._query("entity_kind", {"name": name})
        return records[0]["kind"] if records else None

    # 用疾病名读取症状关系，返回疾病及症状元组；没有结果时返回 None。
    def find_symptoms(self, disease: str) -> DiseaseSymptoms | None:
        records = self._query("symptoms", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseaseSymptoms(record["disease"], tuple(record["symptoms"]))

    # 复用批量查询并取一个症状的疾病记录，查不到时返回 None。
    def find_diseases(self, symptom: str) -> SymptomDiseases | None:
        return self.find_diseases_for_symptoms((symptom,)).get(symptom)

    # 一次查询多个症状，返回症状名到疾病关联记录的映射。
    def find_diseases_for_symptoms(self, symptoms: tuple[str, ...]) -> dict[str, SymptomDiseases]:
        records = self._query("diseases", {"symptoms": list(symptoms)})
        return {
            record["symptom"]: SymptomDiseases(record["symptom"], tuple(record["diseases"])) for record in records
        }

    # 查询疾病关联检查，返回带项目名的记录或 None。
    def find_checks(self, disease: str) -> DiseaseChecks | None:
        records = self._query("checks", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseaseChecks(record["disease"], tuple(record["checks"]))

    # 按检查名反查疾病，返回疾病列表及关联总数，空查询返回 None。
    def find_diseases_by_check(self, check: str) -> CheckDiseases | None:
        records = self._query("diseases_by_check", {"check": check})
        if not records:
            return None
        record = records[0]
        return CheckDiseases(record["check_name"], tuple(record["diseases"]), record["total"])

    # 按宜吃或忌吃方向查食物，返回项目及冲突记录数。
    def find_foods(self, disease: str, preference: DietPreference) -> DiseaseFoods | None:
        records = self._query("foods", {"disease": disease, "relation": FOOD_RELATIONS[preference]})
        if not records:
            return None
        record = records[0]
        return DiseaseFoods(record["disease"], tuple(record["foods"]), record["conflict_count"])

    # 从食物反查特定饮食方向的疾病，返回疾病名单、总数和冲突数。
    def find_diseases_by_food(self, food: str, preference: DietPreference) -> FoodDiseases | None:
        records = self._query("diseases_by_food", {"food": food, "relation": FOOD_RELATIONS[preference]})
        if not records:
            return None
        record = records[0]
        return FoodDiseases(record["food"], tuple(record["diseases"]), record["total"], record["conflict_count"])

    # 用疾病名和 limit 查关联药品，返回截取后的药品名单及图谱关联总数。
    def find_drugs(self, disease: str, *, limit: int = 10) -> DiseaseDrugs | None:
        # Cypher 是 Neo4j 的查询语言。疾病名作为参数传入，返回药品名单与关联总数。
        records = self._query("drugs", {"disease": disease, "limit": limit})
        if not records:
            return None
        record = records[0]
        return DiseaseDrugs(record["disease"], tuple(record["drugs"]), record["total"])

    # 按药品反查关联疾病，返回疾病名单和总数。
    def find_diseases_by_drug(self, drug: str) -> DrugDiseases | None:
        records = self._query("diseases_by_drug", {"drug": drug})
        if not records:
            return None
        record = records[0]
        return DrugDiseases(record["drug_name"], tuple(record["diseases"]), record["total"])

    # 查询疾病简介字段，返回疾病名及简介，缺记录时返回 None。
    def find_description(self, disease: str) -> DiseaseDescription | None:
        records = self._query("description", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseaseDescription(record["disease"], record["description"])

    # 查询疾病的病因说明，返回疾病名及原文，缺记录时返回 None。
    def find_cause(self, disease: str) -> DiseaseCause | None:
        records = self._query("cause", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseaseCause(record["disease"], record["cause"])

    # 查询疾病的预防字段，返回疾病名及原文，缺记录时返回 None。
    def find_prevention(self, disease: str) -> DiseasePrevention | None:
        records = self._query("prevention", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseasePrevention(record["disease"], record["prevention"])

    # 查询并发症关系，返回疾病名和并发症名称元组。
    def find_complications(self, disease: str) -> DiseaseComplications | None:
        records = self._query("complications", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseaseComplications(record["disease"], tuple(record["complications"]))

    # 查询易感人群字段，返回疾病名和该字段原文。
    def find_susceptible_groups(self, disease: str) -> DiseaseSusceptibility | None:
        records = self._query("susceptible_groups", {"disease": disease})
        if not records:
            return None
        record = records[0]
        return DiseaseSusceptibility(record["disease"], record["groups"])

    # 将库内治疗方式、病程和预后整理为统一记录，缺值用空字段表示。
    def find_treatment(self, disease: str) -> DiseaseTreatment | None:
        records = self._query("treatment", {"disease": disease})
        if not records:
            return None
        record = records[0]
        methods = record["methods"]
        if isinstance(methods, str):
            methods = [methods]
        return DiseaseTreatment(
            record["disease"], tuple(methods or ()), record["duration"] or "", record["outcome"] or "",
        )

    # 优先读取科室关系，必要时回退到节点字段，返回去重后的科室列表。
    def find_departments(self, disease: str) -> DiseaseDepartments | None:
        records = self._query("departments", {"disease": disease})
        if not records:
            return None
        record = records[0]
        departments = record["departments"]
        if not departments:
            stored = record["recorded_departments"]
            departments = [stored] if isinstance(stored, str) else stored or []
        names = tuple(name for name in dict.fromkeys(item.strip() for item in departments) if name)
        return DiseaseDepartments(record["disease"], names)

    # 复用批量查询取单个药品的厂商记录，查不到时返回 None。
    def find_producers(self, drug: str) -> DrugProducers | None:
        return self.find_producers_for_drugs((drug,)).get(drug)

    # 根据药名批量查厂商，返回以药名为键的记录，正式记录和候选简称分字段保存。
    def find_producers_for_drugs(self, drugs: tuple[str, ...]) -> dict[str, DrugProducers]:
        # 一次提交整批药名。用药名作为字典键，应用层可按原名单查到各自的厂商记录。
        return {
            record["drug"]: DrugProducers(record["drug"], tuple(record["producers"]), tuple(record["candidates"]))
            for record in self._query("producers", {"drugs": list(drugs)})
        }

    def find_disease_in_symptom_phrase(self, mention: str) -> str | None:
        rows = self._fixed_read(RESOLVE_DISEASE_IN_SYMPTOM_PHRASE, {"mention": mention})
        return rows[0]["disease"] if len(rows) == 1 else None

    def find_drugs_for_producers(self, producers: tuple[str, ...]) -> dict[str, ProducerDrugs]:
        rows = self._query("drugs_for_producers", {"producers": list(producers)})
        grouped: dict[str, tuple[set[str], set[str]]] = {}
        for row in rows:
            name, drug = row["producer"], (row["drug"] or "").strip()
            if (name not in producers or name == "资料不足" or "Producer" not in row["producer_kinds"]
                    or not drug or drug == name):
                continue
            recorded, candidates = grouped.setdefault(name, (set(), set()))
            (candidates if row["producer_status"] == "candidate" else recorded).add(drug)
        return {name: ProducerDrugs(name, tuple(sorted(records)), tuple(sorted(candidates - records)))
                for name, (records, candidates) in grouped.items()}

    # 在配置的数据库中执行带参数的只读 Cypher，返回驱动记录列表；故障转成查询不可用异常。
    def _query(self, task: str, parameters: dict[str, str | int | list[str]]) -> Sequence[Mapping[str, Any]]:
        if self.generated_read is not None:
            return self.generated_read(task, parameters)
        return self._fixed_read(LEGACY_QUERIES[task], parameters)

    def _fixed_read(self, statement: str, parameters: dict) -> Sequence[Mapping[str, Any]]:
        # 咨询统一走 Neo4j 的读路由。驱动异常转成上层统一识别的查询异常。
        try:
            records, _, _ = self.driver.execute_query(
                Query(statement, timeout=3),
                parameters_=parameters,
                database_=self.database,
                routing_="r",
            )
        except (DriverError, Neo4jError) as error:
            raise HealthGraphLookupUnavailable from error
        return records
