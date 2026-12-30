from typing import Annotated

from langchain_core.tools import StructuredTool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from health_qa.application.agents.graph_tools import EntityName, GraphQuery, Operation, lookup_graph_record
from health_qa.application.answers import GraphEvidence
from health_qa.application.drug_producer_qa import RELATED_DRUG_RELATION, answer_drug_producers, answer_related_drugs
from health_qa.application.consultation_trace import ConsultationTrace
from health_qa.application.hybrid_retrieval import EvidenceFocus, HybridLiteratureSearch
from health_qa.domain.faq import FAQSearch
from health_qa.domain.health_graph import HealthGraphLookup, HealthGraphLookupUnavailable
from health_qa.domain.literature import LiteratureSearch
from health_qa.domain.product_names import ProductField, ProductIdentity, ProductNameResolution, registration_codes, resolve_name


class SymptomQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    symptom: EntityName = Field(description="填写要核对的单个完整症状名称，保留构成名称的修饰词。")


GraphCitation = Annotated[str, StringConstraints(pattern=r"^G[1-9]\d*$")]
GRAPH_CANDIDATE_BATCH_SIZE = 10


class EvidenceQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
    candidate_diseases: list[EntityName] = Field(
        default_factory=list, max_length=3,
        description="依赖上轮图谱时可选择回执中的具体疾病或并发症，独立问题留空。",
    )
    graph_citation: GraphCitation | None = Field(default=None, description="继续查询上轮图谱返回的对象时填写其引用编号。")
    keywords: list[EntityName] = Field(default_factory=list, max_length=5, description="核心实体与关键词，避免无关词。")


class LiteratureQuery(EvidenceQuery):
    candidate_offset: int = Field(default=0, ge=0, description="按 graph_citation 分批查图谱名单时的起始位置，从零开始。")
    evidence_focus: EvidenceFocus = Field(
        default="detail",
        description=(
            "【文献查询目标】\n- overview：有哪些相关研究或研究概况。"
            "\n- detail：精确数据、方法、指标或结论中的某一细节。\n- mixed：本次明确要求概况和细节。"
        ),
    )


class EntityQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: EntityName


class ProductNameQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=100)]
    identifier: Annotated[str, StringConstraints(strip_whitespace=True, max_length=40)] = ""
    qualifiers: list[EntityName] = Field(
        default_factory=list, max_length=4, description="原话中的品牌、明确要求的剂型或厂商，可留空。",
    )
    search_terms: list[EntityName] = Field(
        default_factory=list, max_length=5,
        description="由模型推测的少量标准写法、简称展开、拼写纠正或混写还原，仅用于查找候选。",
    )
    requested_field: ProductField = Field(default="other", description="功效或用途、成分、厂商或其他查询。")


class DrugProducerQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    graph_citation: GraphCitation = Field(description="上轮 related_drugs 返回的药品名单引用编号。")


# 凭编号读取本轮已保存的非空图谱证据。编号无效或没有内容时抛异常。
def _observed_record(config: RunnableConfig, citation: str) -> GraphEvidence:
    # 模型只提交 G1 这类编号。应用层从当前请求的证据中找回对应记录。
    for record in config.get("configurable", {}).get("graph_evidence", ()):
        if record.id == citation and record.values:
            return record
    raise ValueError("Missing prior graph evidence")


# 用已核实的图谱候选扩展原查询，返回供文献或 FAQ 检索使用的字符串。
def _ground_query(query: str, config: RunnableConfig, citation: str | None,
                  diseases: list[str] | None, question_label: str, offset: int = 0) -> str:
    if offset and (not citation or diseases):
        raise ValueError("A candidate offset requires a graph citation without explicit candidates")
    if citation:
        # 后续文献或 FAQ 查询可以使用图谱名单。指定候选时，必须是该名单的子集。
        record = _observed_record(config, citation)
        if diseases and not set(diseases).issubset(record.values):
            raise ValueError("Candidates do not belong to cited evidence")
        names = diseases or record.values[offset:offset + GRAPH_CANDIDATE_BATCH_SIZE]
        if not names:
            raise ValueError("Candidate offset is outside the graph record")
        return f"{record.entity}的关联对象：{'、'.join(names)}。{question_label}：{query}"
    if diseases:
        return f"候选疾病：{'、'.join(diseases)}。{question_label}：{query}"
    return query


# 将应用查询包装成 LangChain 工具，返回按工具名索引的字典。
def consultation_tools(
    graph: HealthGraphLookup | None, literature: LiteratureSearch, faq: FAQSearch | None = None,
    *, hybrid: HybridLiteratureSearch | None = None, product_graph: HealthGraphLookup | None = None,
) -> dict[str, StructuredTool]:
    product_graph = product_graph if product_graph is not None else graph

    # 用症状名查关联疾病，返回图谱查询对象，库中没有该症状时返回 None。
    def lookup_symptom_diseases(symptom: str):
        if graph is None:
            raise HealthGraphLookupUnavailable
        return graph.find_diseases(symptom)

    # 检索与问题和已验证候选相关的原文。返回多路检索结果或基础文献片段列表。
    def search_literature(
        query: str, config: RunnableConfig, candidate_diseases: list[str] | None = None,
        keywords: list[str] | None = None, evidence_focus: EvidenceFocus = "detail", graph_citation: str | None = None,
        candidate_offset: int = 0,
    ):
        query = _ground_query(query, config, graph_citation, candidate_diseases, "文献问题", candidate_offset)
        if hybrid is not None:
            return hybrid.retrieve(query, keywords, evidence_focus=evidence_focus)
        return literature.search(query)

    # 用实体与操作定位只读图谱查询，返回结构化记录；关联药品分支返回带引用的查询答复。
    def query_health_graph(entity: str, operation: Operation, config: RunnableConfig):
        if operation == "related_drugs":
            return answer_related_drugs(entity, graph, config["configurable"].get("trace") or ConsultationTrace())
        return lookup_graph_record(graph, entity, operation)

    # 根据上一跳引用取出关系正确的药名名单，返回厂商记录、候选简称和缺失提示。
    def lookup_drug_producers(graph_citation: str, config: RunnableConfig):
        # 第二跳只接受第一跳「疾病关联药品」的证据。逐个使用其中的真实药名核对厂商。
        record = _observed_record(config, graph_citation)
        if record.relation != RELATED_DRUG_RELATION:
            raise ValueError("Expected a related drugs record")
        return answer_drug_producers(record.values, graph, config["configurable"].get("trace") or ConsultationTrace())

    # 核对图谱中的精确名称，返回原名称及其命中的实体类型列表。
    def resolve_health_entity(name: str):
        if graph is None:
            raise HealthGraphLookupUnavailable
        return {"name": name, "entity_types": graph.find_entity_types(name)}

    # 按名称、别称和文号核对产品，返回唯一匹配、候选或无结果等结构化状态。
    def resolve_product_name(
        name: str, identifier: str = "", qualifiers: list[str] | None = None, requested_field: ProductField = "other",
        search_terms: list[str] | None = None,
    ) -> ProductNameResolution:
        identifier = identifier or next(iter(registration_codes(name)), "")
        options = {
            "qualifiers": tuple(qualifiers or ()), "requested_field": requested_field,
            "search_terms": tuple(search_terms or ()),
        }
        if identifier:
            return ProductNameResolution(name, identifier, requested_field)
        if product_graph is None:
            raise HealthGraphLookupUnavailable
        products = tuple(ProductIdentity(name, "drug") for name in product_graph.list_drug_names())
        return resolve_name(name, products, **options)

    # 用问题、关键词和可选图谱限定查已发布 FAQ，返回条目列表。FAQ 未配置时返回空列表。
    def search_faq(query: str, config: RunnableConfig, keywords: list[str] | None = None,
                   graph_citation: str | None = None, candidate_diseases: list[str] | None = None):
        query = _ground_query(query, config, graph_citation, candidate_diseases, "常见问题")
        return faq.search(query, keywords or []) if faq is not None else []

    # LangChain 用这些描述和参数结构告诉模型有哪些工具、该怎样传参。Python 负责真正执行。
    tools = (
        StructuredTool.from_function(
            lookup_symptom_diseases,
            description="【用途】\n- 从只读 Neo4j 知识图谱反查关联疾病。\n【输入】\n- 每次核对单个症状。",
            args_schema=SymptomQuery,
        ),
        StructuredTool.from_function(
            search_literature,
            description=("【用途】\n- 检索本地医学文献原文，包括不良反应、风险比较、护理、研究方法和结果。"
                         "\n【图谱依赖】\n- 承接上轮图谱时携带其引用或已核实的候选。"),
            args_schema=LiteratureQuery,
        ),
        StructuredTool.from_function(
            query_health_graph,
            description=(
                "【用途】\n- 按实体名称查只读图谱。"
                "\n【疾病资料】\n- description 简介，symptoms 症状，cause 病因，prevention 预防。"
                "\n- duration 治疗周期，treatment 治疗方式，outcome 治愈资料，susceptible_groups 易感人群。"
                "\n- complications 并发症，departments 科室。"
                "\n【关联与方向】\n- suitable_foods 宜吃、avoid_foods 应避免，从食品反查疾病分别用 diseases_for_suitable_food、diseases_for_avoid_food。"
                "\n- related_drugs 疾病查药品，diseases_for_drug 药品查疾病，producers 药品查厂商。"
                "\n- checks 疾病查检查，diseases_for_check 检查查疾病。"
            ),
            args_schema=GraphQuery,
        ),
        StructuredTool.from_function(
            lookup_drug_producers,
            description="【用途】\n- 根据上一轮的关联药品名单批量查厂商。\n【结果】\n- 区分已记录厂商、候选简称和缺失记录。",
            args_schema=DrugProducerQuery,
        ),
        StructuredTool.from_function(
            resolve_health_entity,
            description="【用途】\n- 按用户原文核对完整名称的实体类型。\n【后续查询】\n- 单独疾病名默认查简介，单独症状名反查。",
            args_schema=EntityQuery,
        ),
        StructuredTool.from_function(
            resolve_product_name,
            description=(
                "【用途】\n- 按用户原文核对图谱中的药品名称。"
                "\n【输入】\n- name 保留原有简称或错字。search_terms 传模型推测的正确写法或全称。"
                "\n- qualifiers 传原话中的品牌、剂型或厂商。"
                "\n【结果】\n- 唯一精确命中时返回标准名称。文号或备案号缺少登记记录时返回空结果。"
                "\n- 命中模型推测或名称片段时给出候选，仅用于澄清，不能作为功效、适应证或成分的依据。"
            ),
            args_schema=ProductNameQuery,
        ),
        StructuredTool.from_function(
            search_faq,
            description=("【用途】\n- 为标准咨询及常见护理问题检索已审核发布的常见问答。"
                         "\n【核对与补查】\n- 检查适用范围和原文。未命中或范围不符时可继续查文献。"),
            args_schema=EvidenceQuery,
        ),
    )
    return {tool.name: tool for tool in tools}
