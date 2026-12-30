from dataclasses import dataclass
from typing import Literal, Protocol


DietPreference = Literal["suitable", "avoid"]
HealthEntityKind = Literal["disease", "symptom"]


@dataclass(frozen=True)
class DiseaseSymptoms:
    disease: str
    symptoms: tuple[str, ...]


@dataclass(frozen=True)
class SymptomDiseases:
    symptom: str
    diseases: tuple[str, ...]


@dataclass(frozen=True)
class DiseaseChecks:
    disease: str
    checks: tuple[str, ...]


@dataclass(frozen=True)
class CheckDiseases:
    check: str
    diseases: tuple[str, ...]
    total: int


@dataclass(frozen=True)
class DiseaseFoods:
    disease: str
    foods: tuple[str, ...]
    conflict_count: int


@dataclass(frozen=True)
class FoodDiseases:
    food: str
    diseases: tuple[str, ...]
    total: int
    conflict_count: int


@dataclass(frozen=True)
class DiseaseDrugs:
    disease: str
    drugs: tuple[str, ...]
    total: int


@dataclass(frozen=True)
class DrugDiseases:
    drug: str
    diseases: tuple[str, ...]
    total: int


@dataclass(frozen=True)
class DiseaseDescription:
    disease: str
    description: str


@dataclass(frozen=True)
class DiseaseCause:
    disease: str
    cause: str


@dataclass(frozen=True)
class DiseasePrevention:
    disease: str
    prevention: str


@dataclass(frozen=True)
class DiseaseComplications:
    disease: str
    complications: tuple[str, ...]


@dataclass(frozen=True)
class DiseaseSusceptibility:
    disease: str
    groups: str


@dataclass(frozen=True)
class DiseaseTreatment:
    disease: str
    methods: tuple[str, ...]
    duration: str
    outcome: str


@dataclass(frozen=True)
class DiseaseDepartments:
    disease: str
    departments: tuple[str, ...]


@dataclass(frozen=True)
class DrugProducers:
    drug: str
    producers: tuple[str, ...]
    candidate_producers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProducerDrugs:
    producer: str
    drugs: tuple[str, ...]
    candidate_drugs: tuple[str, ...]


class HealthGraphLookup(Protocol):
    # 约定返回与精确名称匹配的所有实体类型。无命中时为空元组。
    def find_entity_types(self, name: str) -> tuple[str, ...]: ...

    # 约定返回药品名称元组，供产品名称识别使用。
    def list_drug_names(self) -> tuple[str, ...]: ...

    # 约定返回名称可确定的实体类型，无法确定时返回 None。
    def find_entity_kind(self, name: str) -> HealthEntityKind | None: ...

    # 约定从疾病查询症状。返回疾病与症状列表，无记录时返回 None。
    def find_symptoms(self, disease: str) -> DiseaseSymptoms | None: ...

    # 约定按症状反查疾病。返回该症状的关联名单，无记录时返回 None。
    def find_diseases(self, symptom: str) -> SymptomDiseases | None: ...

    # 约定批量反查症状，返回按症状名称分组的命中记录。
    def find_diseases_for_symptoms(self, symptoms: tuple[str, ...]) -> dict[str, SymptomDiseases]: ...

    # 约定查询疾病关联的检查项目，无记录时返回 None。
    def find_checks(self, disease: str) -> DiseaseChecks | None: ...

    # 约定反查检查的关联疾病，无记录时返回 None。
    def find_diseases_by_check(self, check: str) -> CheckDiseases | None: ...

    # 约定按宜吃或忌吃方向返回疾病的食物记录，无记录时返回 None。
    def find_foods(self, disease: str, preference: DietPreference) -> DiseaseFoods | None: ...

    # 约定按宜吃或忌吃方向反查食物关联疾病，无记录时返回 None。
    def find_diseases_by_food(self, food: str, preference: DietPreference) -> FoodDiseases | None: ...

    # 约定返回疾病的关联药品和总数。limit 限制返回名单长度，无记录时返回 None。
    def find_drugs(self, disease: str, *, limit: int = 10) -> DiseaseDrugs | None: ...

    # 约定从药名反查图谱关联疾病，无记录时返回 None。
    def find_diseases_by_drug(self, drug: str) -> DrugDiseases | None: ...

    # 约定查询疾病简介，无相应记录时返回 None。
    def find_description(self, disease: str) -> DiseaseDescription | None: ...

    # 约定查询疾病的病因记录，无相应记录时返回 None。
    def find_cause(self, disease: str) -> DiseaseCause | None: ...

    # 约定查询疾病的预防资料，无相应记录时返回 None。
    def find_prevention(self, disease: str) -> DiseasePrevention | None: ...

    # 约定查询疾病关联的并发症，无相应记录时返回 None。
    def find_complications(self, disease: str) -> DiseaseComplications | None: ...

    # 约定查询数据库记录的易感人群，无相应记录时返回 None。
    def find_susceptible_groups(self, disease: str) -> DiseaseSusceptibility | None: ...

    # 约定查询疾病的治疗方式、病程和预后字段，无相应记录时返回 None。
    def find_treatment(self, disease: str) -> DiseaseTreatment | None: ...

    # 约定查询疾病关联科室，无相应记录时返回 None。
    def find_departments(self, disease: str) -> DiseaseDepartments | None: ...

    # 约定查询单个药品的厂商及候选简称，无匹配记录时返回 None。
    def find_producers(self, drug: str) -> DrugProducers | None: ...

    # 约定批量查询厂商，返回按药名索引的查询记录。
    def find_producers_for_drugs(self, drugs: tuple[str, ...]) -> dict[str, DrugProducers]: ...


    def find_disease_in_symptom_phrase(self, mention: str) -> str | None: ...

    def find_drugs_for_producers(self, producers: tuple[str, ...]) -> dict[str, ProducerDrugs]: ...


class HealthGraphLookupUnavailable(RuntimeError):
    pass
