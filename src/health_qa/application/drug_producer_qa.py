import re
from dataclasses import replace

from health_qa.application.answers import GraphEvidence, QuestionAnswer
from health_qa.application.consultation_trace import ConsultationTrace
from health_qa.application.graph_qa import PRODUCER_CANDIDATE_NOTE, UNSPECIFIED_TREATMENT
from health_qa.domain.health_graph import HealthGraphLookup, HealthGraphLookupUnavailable


DRUG_PRODUCER_LOOKUP_LIMIT = 30
RELATED_DRUG_RELATION = "command_drug | recommand_drug"
DRUG_PRODUCER_QUESTION = re.compile(
    r"(?:请问[，,\s]*)?(?P<disease>[\w·（）()\-]+?)\s*"
    r"(?:的?(?:相关|关联|常用)(?:药品|药物|药)(?:有|是)(?:哪些|什么)"
    r"|(?:有|关联|收录了?)(?:哪些|什么)(?:(?:相关|关联)的?)?(?:药品|药物|药)"
    r"|(?:一般|通常)?(?:要|应该|需要|常)?(?:吃|用)(?:什么|哪些)(?:药品|药物|药))"
    r"[？?。；;，,]\s*(?:(?:这些|这批|上述)(?:药品|药物|药)|它们)(?:各自|分别|都)?"
    r"(?:(?:是)?(?:由)?(?:谁|(?:哪(?:些|家|个)|什么)(?:厂商|厂家|企业|药企|公司))"
    r"(?:来)?(?:生产|制造)(?:的)?|的?(?:生产)?(?:厂商|厂家|制造商)(?:各自|分别|都)?"
    r"是(?:谁|什么|哪(?:几|些|家)(?:家|企业|公司)?))[？?。！!]*"
)


def related_producer_disease(question: str) -> str | None:
    match = DRUG_PRODUCER_QUESTION.fullmatch(question)
    return match["disease"] if match else None


# 清理并去重厂商名称，返回剔除药名本身及占位值后的元组。
def _producer_names(names: tuple[str, ...], drug: str) -> tuple[str, ...]:
    excluded = UNSPECIFIED_TREATMENT | {drug, "", "资料不足"}
    return tuple(dict.fromkeys(name for value in names if (name := value.strip()) not in excluded))


# 按疾病查询关联药品，返回药名、图谱总量及引用；区分查无记录和服务不可用。
def answer_related_drugs(
    disease: str, lookup: HealthGraphLookup | None, trace: ConsultationTrace,
) -> QuestionAnswer:
    unavailable = QuestionAnswer("service_unavailable", "健康知识库暂时无法访问，请稍后再试。")
    if lookup is None:
        return unavailable
    try:
        related = lookup.find_drugs(disease, limit=DRUG_PRODUCER_LOOKUP_LIMIT)
    except HealthGraphLookupUnavailable:
        return unavailable
    if related is None or not related.drugs:
        return QuestionAnswer("insufficient_information", f"知识库暂未查到与「{disease}」关联的药品记录。")

    # 第一步记录本次取回的药名和图谱总数。后续工具通过引用取回名单，无需解析答复正文。
    evidence = [GraphEvidence("G1", related.disease, RELATED_DRUG_RELATION, related.drugs, related.total)]
    count = len(related.drugs)
    lead = f"知识库收录了与「{related.disease}」关联的 {related.total} 项药品记录。"
    if related.total > count:
        lead += f"本次列出前 {count} 项。"
    trace.record("drug_lookup_scope", checked=count, total=related.total)
    names = "、".join(related.drugs)
    return QuestionAnswer("ok", f"{lead}\n{names}。[G1]", origin="graph", graph_sources=evidence)


# 对给定药名批量查询厂商，返回带引用的厂商记录、待确认简称及缺失提示。
def answer_drug_producers(
    drugs: tuple[str, ...], lookup: HealthGraphLookup | None, trace: ConsultationTrace,
    *, start_citation: int = 1,
) -> QuestionAnswer:
    unavailable = QuestionAnswer("service_unavailable", "厂商资料查询暂不可用，请稍后重试。", degraded=True)
    if lookup is None:
        return unavailable
    try:
        producers = lookup.find_producers_for_drugs(drugs)
    except HealthGraphLookupUnavailable:
        return unavailable

    evidence: list[GraphEvidence] = []
    notes = []
    missing = []
    confirmed = 0
    candidates = 0
    # 按首跳名单逐项处理。库内厂商优先，候选简称单独标注，缺失项也保留计数。
    for drug in drugs:
        producer = producers.get(drug)
        recorded = _producer_names(producer.producers, drug) if producer else ()
        candidate = _producer_names(producer.candidate_producers, drug) if producer else ()
        if not recorded and not candidate:
            missing.append(drug)
            continue
        citation = f"G{len(evidence) + start_citation}"
        if recorded:
            confirmed += 1
            evidence.append(GraphEvidence(citation, drug, "drugs_of", recorded, len(recorded), producer_status="recorded"))
            notes.append(f"「{drug}」的厂商记录为{'、'.join(recorded)}。[{citation}]")
        else:
            candidates += 1
            evidence.append(GraphEvidence(
                citation, drug, "drugs_of", candidate, len(candidate), PRODUCER_CANDIDATE_NOTE, "candidate",
            ))
            notes.append(f"「{drug}」的厂商候选简称为{'、'.join(candidate)}，有待核实。[{citation}]")

    if missing:
        names = "、".join(missing)
        notes.append(f"另有 {len(missing)} 项厂商资料不足，可凭包装或说明书上的批准文号核对。涉及{names}。")
    trace.record("producer_lookup_scope", confirmed=confirmed, candidates=candidates, missing=len(missing))
    status = "ok" if confirmed or candidates else "insufficient_information"
    return QuestionAnswer(status, "\n\n".join(notes), origin="graph", graph_sources=evidence or None)


def combine_related_producers(related: GraphEvidence, producers: QuestionAnswer) -> QuestionAnswer:
    count = len(related.values)
    limit = f"，本次核对前 {count} 项" if related.total and related.total > count else ""
    summary = f"现有资料记录了「{related.entity}」与 {related.total or count} 项药品的关联{limit}。具体用药请由医生或药师评估。[{related.id}]"
    return replace(producers, answer=f"{summary}\n\n{producers.answer}", origin="graph",
                   graph_sources=[related, *(producers.graph_sources or ())])
