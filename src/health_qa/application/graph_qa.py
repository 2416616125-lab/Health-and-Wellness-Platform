import re
from collections.abc import Callable

from health_qa.application.answers import GraphEvidence, QuestionAnswer
from health_qa.domain.health_graph import (
    DietPreference,
    DiseaseTreatment,
    HealthGraphLookup,
    HealthGraphLookupUnavailable,
    SymptomDiseases,
)


DISEASE_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
    r"(?:(?:都)?(?:通常|一般)?(?:会)?有(?:哪些|什么)(?:常见)?(?:症状|表现)"
    r"|的(?:常见)?(?:症状|表现)是(?:哪些|什么))[呢]?[？?。！!]*"
)
SYMPTOM_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:(?:我)?出现了?|我有)?(?P<symptom>[\w·（）()\-]+?)\s*"
    r"(?:(?:可能)?(?:和|与)(?:哪些|什么)(?:疾病|病)(?:有关|相关)"
    r"|(?:可能)?(?:对应|涉及)(?:哪些|什么)(?:疾病|病)"
    r"|可能是(?:哪些|什么)(?:疾病|病)(?:的(?:症状|表现)|引起的)?"
    r"|(?:可能)?(?:是)?由(?:哪些|什么)(?:疾病|病)引起的"
    r"|是(?:哪些|什么)(?:疾病|病)的(?:症状|表现))"
    r"呢?[？?。！!]*"
)
REPORTED_SYMPTOM_QUESTION = re.compile(
    r"(?:请问[，,:：\s]*)?(?P<speaker>我|本人|用户|患者|顾客|咨询者|来访者|对方|他|她)?"
    r"[ \t]*(?:(?:自述|主诉|反馈|反映|表示|描述|称)(?:说)?|说)?[，,:： \t]*"
    r"(?:今天|刚才|最近|这几天|这两天)?"
    r"(?:出现了?|感觉|觉得|有点|有些|有|突然|经常|总是|老是|一直|会)*"
    r"(?P<symptoms>[^；;。！？!?\n]+?)\s*[，,。]?\s*"
    r"(?:(?:可能|会)?是(?:什么|哪种)(?:疾病|病)|可能(?:有|涉及)哪些(?:疾病|病)"
    r"|(?:有没有|是否有)共同(?:关联|相关)?的?(?:疾病|病)"
    r"|(?:可能)?是?什么原因|是?怎么回事|是?啥情况|怎么了)"
    r"[呢啊]?[？?。！!]*"
)
REPORTED_SYMPTOM_CONNECTOR = r"(?:以及|还有|并伴有|伴有|伴随|和)"
REPORTED_SYMPTOM_SEPARATOR = re.compile(rf"\s*(?:[、，,]\s*{REPORTED_SYMPTOM_CONNECTOR}?|{REPORTED_SYMPTOM_CONNECTOR})\s*")
SYMPTOM_NAME = re.compile(r"[\u4e00-\u9fff]{2,10}")
ADDITIONAL_SYMPTOM_PREFIX = re.compile(
    r"^(?:(?:那|那么)[，,\s]*)?(?:(?:如果|假如|要是)\s*)?"
    r"(?:再加上|加上|同时(?:还)?(?:有|伴有|伴随)|(?:而且|另外)?还(?:伴有|伴随|出现了?|有)?|又(?:出现了?|有)?)\s*"
)
NON_ADDITIVE_TAIL = re.compile(
    r"^(?:想|要|需要|问|查|哪些|什么|怎么|如何|能不能|可以|会不会|会有(?:哪些|什么)|"
    r"是否|多久|治疗|用药|没有|并无|不再|不伴)"
)
CHECK_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
    r"(?:(?:通常|一般)?(?:需要|要|应当|应该)?做(?:哪些|什么)检查(?:项目)?"
    r"|有(?:哪些|什么)(?:相关)?检查(?:项目)?"
    r"|(?:需要|要)检查(?:哪些|什么)(?:项目)?"
    r"|的(?:相关)?检查(?:项目)?(?:有|是)(?:哪些|什么))[呢]?[？?。！!]*"
)
CHECK_DISEASE_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<check>[\w·（）()\-]+?)\s*"
    r"(?:这(?:项|个)(?:检查|检查项目)(?:可能)?(?:(?:和|与)(?:哪些|什么)(?:疾病|病)(?:有关|相关)"
    r"|(?:对应|涉及)(?:哪些|什么)(?:疾病|病))"
    r"|(?:可以|能|能够|可)(?:用于)?(?:检查|查出)(?:哪些|什么)(?:疾病|病))[呢]?[？?。！!]*"
)
FOOD_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)(?:患者)?(?:在?饮食上)?[，,\s]*"
    r"(?:(?P<avoid>(?:(?:应该|需要|应|需)?避免吃?|不能吃|不可以吃|不宜吃|不适合吃|不建议吃|忌吃?)"
    r"(?:哪些|什么)(?:食物|食品)?"
    r"|(?:有)?哪些(?:食物|食品|东西)(?:应避免|不能吃|不宜吃|不适合吃|(?:要|该|应|应该)?少(?:吃|碰))"
    r"|有(?:哪些|什么)(?:饮食禁忌|忌口))"
    r"|(?:宜吃|适合吃|可以吃|能吃|推荐吃|建议吃|应该吃|应吃)(?:哪些|什么)(?:食物|食品)?"
    r"|吃什么(?:食物|食品)?(?:比较)?好"
    r"|(?:有)?哪些(?:食物|食品)(?:适合吃|可以吃|宜吃))[呢]?[？?。！!]*"
)
FOOD_DISEASE_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<food>[\w·（）()\-]+?)(?:这(?:种|类)(?:食物|食品))?\s*"
    r"(?:(?P<avoid>不适合|不宜|不建议)|适合|适宜)"
    r"(?:哪些|什么)(?:种)?(?:疾病|病)(?:的)?(?:患者|人群)?(?:吃|食用)?[呢]?[？?。！!]*"
)
FOOD_DISEASE_QUESTION_REVERSED = re.compile(
    r"(?:请问[，, ]*)?(?:哪些|什么)(?:种)?(?:疾病|病)(?:的)?(?:患者|人群)?\s*"
    r"(?:(?P<avoid>(?:应|应该|需要)?避免(?:吃|食用)?|不能吃|不宜吃|不适合吃|忌吃)"
    r"|适合吃|宜吃|可以吃)(?P<food>[\w·（）()\-]+?)[呢]?[？?。！!]*"
)
DRUG_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
    r"(?:有(?:哪些|什么)(?:相关的?)?(?:药品|药物)(?:记录)?"
    r"|(?:的)?相关(?:药品|药物)(?:有|是)(?:哪些|什么)"
    r"|常用(?:哪些|什么)(?:药品|药物|药))[呢]?[？?。！!]*"
)
DRUG_DISEASE_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:药品[：:]\s*)?(?P<drug>[\w·（）()\-]+?)\s*"
    r"(?:这(?:种|款)(?:药品|药物|药)(?:关联|对应|涉及)(?:哪些|什么)(?:疾病|病)"
    r"|这(?:种|款)(?:药品|药物|药)(?:与|和)(?:哪些|什么)(?:疾病|病)(?:有关|相关)"
    r"|关联(?:哪些|什么)(?:疾病|病)|的相关疾病(?:有|是)(?:哪些|什么)"
    r"|(?:主要)?(?:用于|可以|可|能)?治(?:疗)?(?:哪些|什么)(?:疾病|病))[呢]?[？?。！!]*"
)
DESCRIPTION_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:(?:什么是|请?介绍(?:一下)?)\s*(?P<prefix_disease>[\w·（）()\-]+?)"
    r"|(?P<disease>[\w·（）()\-]+?)\s*(?:是什么(?:疾病|病)?|的基本介绍是什么))[呢]?[？?。！!]*"
)
CAUSE_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:为什么会(?:得|患上?|发生)\s*(?P<prefix_disease>[\w·（）()\-]+?)"
    r"|(?P<disease>[\w·（）()\-]+?)\s*(?:(?:的)?(?:病因|发病原因|原因)(?:是|有)(?:什么|哪些)"
    r"|(?:是)?(?:怎么|如何|(?:由)?什么原因)(?:引起|导致)的))[呢]?[？?。！!]*"
)
PREVENTION_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:(?:怎么|如何|怎样)(?:才能)?预防\s*(?P<prefix_disease>[\w·（）()\-]+?)"
    r"|(?P<disease>[\w·（）()\-]+?)\s*(?:(?:通常|一般)?(?:怎么|如何|怎样)预防"
    r"|(?:的)?预防(?:方法|措施)(?:有|是)(?:哪些|什么)"
    r"|有(?:哪些|什么)预防(?:方法|措施)))[呢]?[？?。！!]*"
)
COMPLICATION_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
    r"(?:(?:可能)?(?:会)?(?:有|出现|引起)(?:什么|哪些)(?:常见)?并发症"
    r"|(?:可能)?(?:会)?并发(?:什么|哪些)(?:疾病|病)"
    r"|(?:的)?(?:常见)?并发症(?:有|是)(?:什么|哪些))[呢]?[？?。！!]*"
)
SUSCEPTIBILITY_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:(?:什么|哪些)(?:人群|人)(?:更|比较)?容易(?:得|患上?)\s*"
    r"(?P<prefix_disease>[\w·（）()\-]+?)"
    r"|(?P<disease>[\w·（）()\-]+?)\s*(?:(?:的)?(?:易感|高发|好发)人群(?:有|是)(?:什么|哪些)(?:人群|人)?"
    r"|(?:更)?(?:好发于|多见于|容易发生在)(?:什么|哪些)(?:人群|人)))[呢]?[？?。！!]*"
)
DEPARTMENT_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
    r"(?:(?:一般|通常)?(?:应该|需要|要|可以|应)?(?:挂|看|去)(?:哪(?:个|些)|什么)(?:科室|科)"
    r"|(?:属于|对应)(?:哪(?:个|些)|什么)(?:科室|科)"
    r"|(?:的)?(?:就诊|所属)科室(?:有|是)(?:哪(?:个|些)|什么))[呢]?[？?。！!]*"
)
PRODUCER_QUESTION = re.compile(
    r"(?:请问[，, ]*)?(?:药品[：:]\s*)?(?P<drug>[\w·（）()\-]+?)\s*"
    r"(?:(?:是)?(?:由)?(?:谁|(?:哪(?:个|家|些)|什么)(?:厂家|厂商|公司|企业))生产(?:的)?"
    r"|(?:的)?(?:(?:生产)?(?:厂家|厂商)|生产企业|制造商)(?:有|是)(?:谁|哪(?:个|家|些)|什么)(?:厂家|厂商|公司|企业)?"
    r"|有(?:哪些|什么)生产(?:厂家|厂商|企业))[呢]?[？?。！!]*"
)
PRODUCER_CANDIDATE_NOTE = (
    "厂商候选简称来自 medical.json 的药品原始展示名，具体产品的生产企业请按批准文号或包装核对。"
)

UNSPECIFIED_GROUPS = frozenset({"无特定人群", "无特殊人群", "无明确人群", "不详", "未知", "无"})
UNSPECIFIED_TREATMENT = frozenset({"无", "不详", "未知", "暂无", "暂无数据", "暂无资料", "未明确", "尚不明确"})

TREATMENT_QUESTIONS = {
    "duration": re.compile(
        r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
        r"(?:(?:一般|通常|大概)?(?:需要|要)?治疗(?:多长时间|多久)"
        r"|(?:的)?治疗(?:周期|时间)(?:是)?(?:多长时间|多久|多长)"
        r"|(?:一般|通常|大概)?(?:需要|要)?(?:多久|多长时间)(?:能|可以|才能)(?:治愈|治好))[呢]?[？?。！!]*"
    ),
    "outcome": re.compile(
        r"(?:请问[，, ]*)?(?P<disease>[\w·（）()\-]+?)\s*"
        r"(?:(?:的)?(?:治愈率|治愈概率|治愈几率)(?:是|有)?(?:多少|多高|多大)"
        r"|(?:能不能|是否能|是否可以)(?:治愈|治好)"
        r"|(?:能|可以)(?:治愈|治好)吗)[呢]?[？?。！!]*"
    ),
    "methods": re.compile(
        r"(?:请问[，, ]*)?(?:(?:怎么|如何|怎样)(?:进行)?治疗\s*(?P<prefix_disease>[\w·（）()\-]+?)"
        r"|(?P<disease>[\w·（）()\-]+?)\s*(?:(?:一般|通常)?(?:怎么|如何|怎样)(?:进行)?治(?:疗)?"
        r"|(?:的)?治疗(?:方法|方式)(?:有|是)(?:哪些|什么)"
        r"|有(?:哪些|什么)治疗(?:方法|方式)))[呢]?[？?。！!]*"
    ),
}


# 清理图谱字段的空白并按长度截取，返回可直接展示的原文摘录。
def graph_text_excerpt(text: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= 400:
        return cleaned
    excerpt = cleaned[:399]
    last_sentence = max(excerpt.rfind(mark) for mark in "。！？")
    if last_sentence >= 199:
        excerpt = excerpt[:last_sentence + 1]
    return excerpt.rstrip() + "…"


# 按所问字段挑选病程、方式或预后的图谱内容，返回带说明的答复，缺字段时返回 None。
def treatment_answer(treatment: DiseaseTreatment, topic: str) -> QuestionAnswer | None:
    if topic == "methods":
        methods = (" ".join(method.split()) for method in treatment.methods)
        text = "、".join(dict.fromkeys(
            method for method in methods
            if method and method.rstrip(" 。！？.!?") not in UNSPECIFIED_TREATMENT
        ))
        heading = "治疗方式"
        note = "这些是知识库收录的方式，具体治疗方案需由医务人员评估。"
    elif topic == "duration":
        text = treatment.duration
        heading = "治疗周期"
        note = "记录中的时间仅供了解，个人治疗周期会随病情和治疗情况而变化。"
    else:
        text = treatment.outcome
        heading = "治愈相关"
        note = "图谱没有独立的统计来源和适用人群字段，这条记录不足以判断个人预后。"

    excerpt = graph_text_excerpt(text)
    if not excerpt or excerpt.rstrip(" 。！？.!?") in UNSPECIFIED_TREATMENT:
        return None
    return QuestionAnswer("ok", f"{treatment.disease}的知识库{heading}资料：\n{excerpt}\n{note}")


SYMPTOM_DISEASE_RELATION = "has_symptom (反查)"
SYMPTOM_INTERSECTION_RELATION = "symptom_intersection"
MAX_SYMPTOM_REWRITE_ROUNDS = 2
MAX_SYMPTOM_FILTERS = 20
MISSING_SYMPTOM_SCOPE = QuestionAnswer("clarification_required", "请补充要与本轮表现一起核对的原有症状。")


class SymptomRewriteUnavailable(RuntimeError):
    pass


# 将一项症状的疾病名单包装成带编号的图谱证据，可附上未改写的症状表述。
def symptom_disease_evidence(related: SymptomDiseases, citation: str = "G1", *, original: str | None = None) -> GraphEvidence:
    note = f"问句中的「{original}」按「{related.symptom}」核对。" if original and original != related.symptom else None
    return GraphEvidence(
        citation, related.symptom, SYMPTOM_DISEASE_RELATION, related.diseases, len(related.diseases),
        note,
    )


# 从症状证据生成含候选预览和出处编号的一条说明。
def symptom_disease_summary(evidence: GraphEvidence) -> str:
    examples = evidence.values[:4]
    names = "、".join(examples)
    suffix = "等" if len(examples) < len(evidence.values) else ""
    return f"{evidence.entity}可能与{names}{suffix}有关。[{evidence.id}]"


# 把单项症状的图谱关联整理成可展示的答复，完整名单放在参考依据中。
def related_diseases_answer(related: SymptomDiseases) -> QuestionAnswer:
    displayed = related.diseases[:10]
    names = "、".join(displayed)
    remaining = len(related.diseases) - len(displayed)
    more = f"另有{remaining}种相关疾病未列出。" if remaining > 0 else ""
    return QuestionAnswer(
        "ok",
        f"与{related.symptom}相关的疾病包括{names}。[G1]"
        f"{more}完整名单可展开参考依据查看。",
        origin="graph", graph_sources=[symptom_disease_evidence(related)],
    )


# 解析符合预设结构的症状问句，返回是否有陈述主体以及各项症状；不匹配时返回 None。
def reported_symptom_mentions(question: str) -> tuple[bool, tuple[str, ...]] | None:
    match = REPORTED_SYMPTOM_QUESTION.fullmatch(question)
    if match is None:
        return None
    names = tuple(REPORTED_SYMPTOM_SEPARATOR.split(match["symptoms"].strip()))
    if not all(SYMPTOM_NAME.fullmatch(name) for name in names):
        return None
    return bool(match["speaker"]), names


# 提取明确要加入上一轮的症状，返回去重元组。没有新增症状时返回空元组。
def additional_symptom_mentions(question: str) -> tuple[str, ...]:
    prefix = ADDITIONAL_SYMPTOM_PREFIX.match(question)
    if prefix is None:
        return ()
    tail = question[prefix.end():].rstrip(" 。！!？?呢吗啊呀")
    if graph_question_target(tail) or NON_ADDITIVE_TAIL.match(tail):
        return ()
    reported = reported_symptom_mentions(tail)
    names = reported[1] if reported else tuple(REPORTED_SYMPTOM_SEPARATOR.split(tail))
    if not all(SYMPTOM_NAME.fullmatch(name) and not NON_ADDITIVE_TAIL.match(name) for name in names):
        return ()
    return tuple(dict.fromkeys(names))


# 从已核对的图谱证据提取可继承到下一轮的筛选条件。
def verified_symptom_scope(answer: QuestionAnswer) -> tuple[str, ...]:
    records = answer.graph_sources or ()
    if answer.origin != "graph" or any(record.relation not in {
        SYMPTOM_DISEASE_RELATION, SYMPTOM_INTERSECTION_RELATION,
    } for record in records):
        return ()
    names = tuple(dict.fromkeys(record.entity for record in records
                               if record.relation == SYMPTOM_DISEASE_RELATION and record.values))
    if any(record.relation == SYMPTOM_INTERSECTION_RELATION for record in records):
        return names
    return names if len(names) == 1 and answer.status == "ok" else ()


# 按共同出现求各症状疾病名单的交集，保留每项原始依据及交集结果。
def _symptom_intersection_answer(evidence: list[GraphEvidence], original_names: tuple[str, ...]) -> QuestionAnswer:
    symptoms = "、".join(original_names)
    first, *other = evidence
    common = set(first.values).intersection(*(record.values for record in other))
    diseases = tuple(disease for disease in first.values if disease in common)
    intersection = GraphEvidence(
        f"G{len(evidence) + 1}", "、".join(record.entity for record in evidence), SYMPTOM_INTERSECTION_RELATION,
        diseases, len(diseases), "根据每项症状的完整关联名单求交集。",
    )
    citation = f"[{intersection.id}]"
    if diseases:
        examples = diseases[:4]
        names = "、".join(examples)
        result = f"合起来看，现有资料中同时与{symptoms}关联的疾病有 {len(diseases)} 种"
        result += f"，例如{names}。" if len(examples) < len(diseases) else f"，分别是{names}。"
        status = "ok"
    else:
        result = f"现有资料中未查到同时与{symptoms}关联的疾病。"
        status = "insufficient_information"
    return QuestionAnswer(status, f"{result}{citation}", origin="graph",
                          graph_sources=[*evidence, intersection])


# 处理可直接识别的症状反查问法，返回查库答复或表示交给其他分支的 None。
def reported_symptom_answer(question: str, lookup: HealthGraphLookup | None) -> QuestionAnswer | None:
    parsed = reported_symptom_mentions(question)
    if parsed is None:
        return None
    speaker, mentions = parsed
    if not speaker and len(mentions) == 1:
        return None
    return symptom_query_answer({name: (name,) for name in mentions}, lookup)


# 单项直接查，多项批量查，统一返回按症状名索引的命中记录。
def _lookup_symptom_names(names: tuple[str, ...], lookup: HealthGraphLookup) -> dict[str, SymptomDiseases]:
    if len(names) == 1:
        result = lookup.find_diseases(names[0])
        return {names[0]: result} if result is not None else {}
    return lookup.find_diseases_for_symptoms(names)


# 按顺序为每个原始表述选取首个查到记录的查询词，返回原表述到图谱记录的映射。
def _match_symptoms(
    candidates: dict[str, tuple[str, ...]], related: dict[str, SymptomDiseases],
) -> dict[str, SymptomDiseases]:
    matched: dict[str, SymptomDiseases] = {}
    for original, alternatives in candidates.items():
        for name in alternatives:
            if name in related and related[name].diseases:
                matched[original] = related[name]
                break
    return matched


# 查询各症状的名称及同义词，只重试未命中项；返回共同关联、部分证据或明确的失败状态。
def symptom_query_answer(
    candidates: dict[str, tuple[str, ...]], lookup: HealthGraphLookup | None, *,
    rewrite_missing: Callable[[dict[str, tuple[str, ...]], int], dict[str, tuple[str, ...]] | None] | None = None,
    on_lookup: Callable[[], None] | None = None,
) -> QuestionAnswer:
    if len(candidates) > MAX_SYMPTOM_FILTERS:
        return QuestionAnswer("clarification_required", "症状条件较多，请选出本次最需要一起核对的症状。")
    names = tuple(dict.fromkeys(name for alternatives in candidates.values() for name in alternatives))
    unavailable = QuestionAnswer("service_unavailable", "健康知识库暂时无法访问，请稍后再试。")
    if lookup is None:
        return unavailable

    def find_related(terms: tuple[str, ...]) -> dict[str, SymptomDiseases]:
        if on_lookup is not None:
            on_lookup()
        return _lookup_symptom_names(terms, lookup)

    try:
        related = find_related(names)
    except HealthGraphLookupUnavailable:
        return unavailable
    matched = _match_symptoms(candidates, related)
    blocked = None
    if rewrite_missing is not None:
        checked = set(names)
        for attempt in range(1, MAX_SYMPTOM_REWRITE_ROUNDS + 1):
            unmatched = {name: queries for name, queries in candidates.items() if name not in matched}
            if not unmatched:
                break
            try:
                rewrites = rewrite_missing(unmatched, attempt)
            except SymptomRewriteUnavailable:
                blocked = "模型服务暂未完成"
                continue
            if rewrites is None:
                blocked = blocked or "本次处理时限内未完成"
                break
            blocked = None
            new_terms = tuple(dict.fromkeys(term for term_list in rewrites.values() for term in term_list
                                            if term not in checked))
            if new_terms:
                try:
                    related = {**related, **find_related(new_terms)}
                except HealthGraphLookupUnavailable:
                    blocked = "知识图谱暂未完成"
                    break
                checked.update(new_terms)
            candidates = {name: tuple(dict.fromkeys((*queries, *rewrites.get(name, ()))))
                          for name, queries in candidates.items()}
            matched = _match_symptoms(candidates, related)
    unique: dict[str, tuple[str, SymptomDiseases]] = {}
    for original, record in matched.items():
        unique.setdefault(record.symptom, (original, record))
    evidence = [symptom_disease_evidence(record, f"G{index}", original=original)
                for index, (original, record) in enumerate(unique.values(), 1)]
    if len(matched) < len(candidates):
        missing = "、".join(f"「{name}」" for name in candidates if name not in matched)
        message = (f"{blocked}{missing}的补充核对，请稍后重试。" if blocked
                   else f"本次未查到{missing}的关联记录。")
        if evidence:
            available = "、".join(matched)
            citations = "".join(f"[{item.id}]" for item in evidence)
            message = f"目前查到了{available}的关联资料。{citations}{message}"
        status = "service_unavailable" if blocked else "insufficient_information"
        return QuestionAnswer(status, message, origin="graph" if evidence else None,
                              graph_sources=evidence or None, degraded=bool(blocked and evidence))
    if len(evidence) > 1:
        return _symptom_intersection_answer(evidence, tuple(matched))

    return QuestionAnswer(
        "ok", symptom_disease_summary(evidence[0]),
        origin="graph", graph_sources=evidence,
    )


GRAPH_QUESTIONS = (
    DISEASE_QUESTION, SYMPTOM_QUESTION, CHECK_QUESTION, CHECK_DISEASE_QUESTION,
    FOOD_QUESTION, FOOD_DISEASE_QUESTION, FOOD_DISEASE_QUESTION_REVERSED,
    DRUG_QUESTION, DRUG_DISEASE_QUESTION, CAUSE_QUESTION, PREVENTION_QUESTION,
    COMPLICATION_QUESTION, SUSCEPTIBILITY_QUESTION, DEPARTMENT_QUESTION, PRODUCER_QUESTION,
    *TREATMENT_QUESTIONS.values(), DESCRIPTION_QUESTION,
)


# 识别旧版图谱问法要求的字段和实体，返回类型与名称或 None。
def graph_question_target(question: str) -> tuple[str, str] | None:
    for pattern in GRAPH_QUESTIONS:
        match = pattern.fullmatch(question)
        if match:
            for kind, name in match.groupdict().items():
                if name and kind != "avoid":
                    return kind.removeprefix("prefix_"), name
    return None


# 判断旧版图谱规则能否识别问题，返回布尔值。
def is_graph_question(question: str) -> bool:
    return graph_question_target(question) is not None


# 按旧版图谱问答规则读取对应记录，返回有内容、无合适证据或服务不可用的答复。
def answer_graph_question(question: str, lookup: HealthGraphLookup | None) -> QuestionAnswer:
    disease_question = DISEASE_QUESTION.fullmatch(question)
    symptom_question = SYMPTOM_QUESTION.fullmatch(question)
    check_question = CHECK_QUESTION.fullmatch(question)
    check_disease_question = CHECK_DISEASE_QUESTION.fullmatch(question)
    food_question = FOOD_QUESTION.fullmatch(question)
    food_disease_question = FOOD_DISEASE_QUESTION.fullmatch(question) or FOOD_DISEASE_QUESTION_REVERSED.fullmatch(question)
    drug_question = DRUG_QUESTION.fullmatch(question)
    drug_disease_question = DRUG_DISEASE_QUESTION.fullmatch(question)
    description_question = DESCRIPTION_QUESTION.fullmatch(question)
    cause_question = CAUSE_QUESTION.fullmatch(question)
    prevention_question = PREVENTION_QUESTION.fullmatch(question)
    complication_question = COMPLICATION_QUESTION.fullmatch(question)
    susceptibility_question = SUSCEPTIBILITY_QUESTION.fullmatch(question)
    department_question = DEPARTMENT_QUESTION.fullmatch(question)
    producer_question = PRODUCER_QUESTION.fullmatch(question)
    treatment_question = next(
        ((topic, match) for topic, pattern in TREATMENT_QUESTIONS.items() if (match := pattern.fullmatch(question))),
        None,
    )
    if not any((
        disease_question, symptom_question, check_question, check_disease_question,
        food_question, food_disease_question, drug_question, drug_disease_question,
        description_question, cause_question, prevention_question, complication_question, susceptibility_question,
        department_question, producer_question, treatment_question,
    )):
        return QuestionAnswer(
            "insufficient_information",
            "可以查询疾病资料、饮食、检查、相关药品、就诊科室以及药品生产厂商。",
        )
    if lookup is None:
        return QuestionAnswer("service_unavailable", "健康知识库暂时无法访问，请稍后再试。")

    try:
        if department_question is not None:
            departments = lookup.find_departments(department_question["disease"])
            if departments is not None and departments.departments:
                names = "、".join(departments.departments)
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，与{departments.disease}相关的就诊科室包括{names}。"
                    "各机构的科室设置可能不同，可向拟就诊机构确认。",
                )
        elif producer_question is not None:
            producers = lookup.find_producers(producer_question["drug"])
            if producers is not None:
                names = "、".join(name for name in producers.producers if name not in {producers.drug, "资料不足"})
                if not names:
                    if producers.candidate_producers:
                        candidates = "、".join(producers.candidate_producers)
                        return QuestionAnswer(
                            "ok", f"{producers.drug}的厂商候选简称包括{candidates}。{PRODUCER_CANDIDATE_NOTE}",
                        )
                    return QuestionAnswer(
                        "insufficient_information", "厂商资料不足，请核对药品包装或说明书上的批准文号。",
                    )
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，{producers.drug}关联的生产厂商包括{names}。"
                    "具体产品的生产信息以包装或说明书标注为准。",
                )
        elif treatment_question is not None:
            topic, match = treatment_question
            disease = match.groupdict().get("prefix_disease") or match["disease"]
            treatment = lookup.find_treatment(disease)
            if treatment is not None:
                answer = treatment_answer(treatment, topic)
                if answer is not None:
                    return answer
        elif complication_question is not None:
            complications = lookup.find_complications(complication_question["disease"])
            if complications is not None and complications.complications:
                names = "、".join(complications.complications)
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，与{complications.disease}相关的并发症包括{names}。"
                    "这些信息供健康科普参考。",
                )
        elif susceptibility_question is not None:
            disease = susceptibility_question["prefix_disease"] or susceptibility_question["disease"]
            susceptibility = lookup.find_susceptible_groups(disease)
            if susceptibility is not None:
                excerpt = graph_text_excerpt(susceptibility.groups)
                if excerpt and excerpt.rstrip(" 。！？.!?") not in UNSPECIFIED_GROUPS:
                    return QuestionAnswer(
                        "ok",
                        f"{susceptibility.disease}的知识库易感人群资料：\n{excerpt}\n"
                        "这些资料反映人群层面的情况，个人风险需结合具体情况判断。",
                    )
        elif prevention_question is not None:
            disease = prevention_question["prefix_disease"] or prevention_question["disease"]
            prevention = lookup.find_prevention(disease)
            if prevention is not None:
                excerpt = graph_text_excerpt(prevention.prevention)
                if excerpt:
                    return QuestionAnswer(
                        "ok",
                        f"{prevention.disease}的知识库预防资料：\n{excerpt}\n"
                        "这些资料供健康科普参考，个人预防措施需结合具体情况。",
                    )
        elif cause_question is not None:
            disease = cause_question["prefix_disease"] or cause_question["disease"]
            cause = lookup.find_cause(disease)
            if cause is not None:
                excerpt = graph_text_excerpt(cause.cause)
                if excerpt:
                    return QuestionAnswer(
                        "ok",
                        f"{cause.disease}的知识库病因资料：\n{excerpt}\n"
                        "个人的具体病因需由医务人员结合情况判断。",
                    )
        elif drug_disease_question is not None:
            related_drug = lookup.find_diseases_by_drug(drug_disease_question["drug"])
            if related_drug is not None and related_drug.diseases:
                displayed = related_drug.diseases[:10]
                names = "、".join(displayed)
                remaining = related_drug.total - len(displayed)
                more = f"另有{remaining}种相关疾病未列出。" if remaining > 0 else ""
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，与{related_drug.drug}关联的疾病包括{names}。"
                    f"{more}如需了解药品适应证或个人用药，请咨询医生或药师。",
                )
        elif drug_question is not None:
            drugs = lookup.find_drugs(drug_question["disease"])
            if drugs is not None and drugs.drugs:
                names = "、".join(drugs.drugs)
                remaining = drugs.total - len(drugs.drugs)
                more = f"另有{remaining}条药品名称记录未列出。" if remaining > 0 else ""
                return QuestionAnswer(
                    "ok",
                    f"知识库收录的{drugs.disease}相关药品名称包括{names}。"
                    f"{more}如需用药，请由医生或药师结合个人情况判断。",
                )
        elif food_disease_question is not None:
            preference: DietPreference = "avoid" if food_disease_question["avoid"] else "suitable"
            related_food = lookup.find_diseases_by_food(food_disease_question["food"], preference)
            if related_food is not None:
                warning = (
                    f"另有{related_food.conflict_count}种疾病的食物记录存在冲突，未列出。"
                    if related_food.conflict_count else ""
                )
                if related_food.diseases:
                    label = "应避免" if preference == "avoid" else "适宜"
                    displayed = related_food.diseases[:10]
                    names = "、".join(displayed)
                    remaining = related_food.total - len(displayed)
                    more = f"另有{remaining}种相关疾病未列出。" if remaining > 0 else ""
                    return QuestionAnswer(
                        "ok",
                        f"知识库在以下疾病的饮食记录中将{related_food.food}标为{label}食物：{names}。"
                        f"{more}{warning}具体饮食需结合个人情况。",
                    )
                if warning:
                    return QuestionAnswer("insufficient_information", f"{warning}当前资料不足，无法给出列表。")
        elif food_question is not None:
            preference: DietPreference = "avoid" if food_question["avoid"] else "suitable"
            foods = lookup.find_foods(food_question["disease"], preference)
            if foods is not None:
                warning = (
                    f"另有{foods.conflict_count}项食物记录存在冲突，未列出。" if foods.conflict_count else ""
                )
                if foods.foods:
                    label = "应避免" if preference == "avoid" else "适宜"
                    names = "、".join(foods.foods)
                    return QuestionAnswer(
                        "ok",
                        f"知识库将以下食物标为{foods.disease}相关的{label}食物：{names}。"
                        f"{warning}具体饮食需结合个人情况。",
                    )
                if warning:
                    return QuestionAnswer("insufficient_information", f"{warning}当前资料不足，无法给出列表。")
        elif check_disease_question is not None:
            related_checks = lookup.find_diseases_by_check(check_disease_question["check"])
            if related_checks is not None and related_checks.diseases:
                displayed = related_checks.diseases[:10]
                names = "、".join(displayed)
                remaining = related_checks.total - len(displayed)
                more = f"另有{remaining}种相关疾病未列出。" if remaining > 0 else ""
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，与{related_checks.check}这项检查相关的疾病包括{names}。"
                    f"{more}具体检查用途和结果需由医务人员结合情况判断。",
                )
        elif check_question is not None:
            checks = lookup.find_checks(check_question["disease"])
            if checks is not None and checks.checks:
                names = "、".join(checks.checks)
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，与{checks.disease}相关的检查项目包括{names}。"
                    "具体需要做哪些检查，由医务人员结合个人情况判断。",
                )
        elif symptom_question is not None:
            related = lookup.find_diseases(symptom_question["symptom"])
            if related is not None and related.diseases:
                return related_diseases_answer(related)
        elif disease_question is not None:
            result = lookup.find_symptoms(disease_question["disease"])
            if result is not None and result.symptoms:
                symptoms = "、".join(result.symptoms)
                return QuestionAnswer(
                    "ok",
                    f"知识库记录中，与{result.disease}关联的症状包括{symptoms}。"
                    "这些信息仅供健康科普参考。",
                )
        elif description_question is not None:
            disease = description_question["prefix_disease"] or description_question["disease"]
            definition = lookup.find_description(disease)
            if definition is not None:
                excerpt = graph_text_excerpt(definition.description)
                if excerpt:
                    return QuestionAnswer("ok", f"{definition.disease}的知识库简介：\n{excerpt}")
    except HealthGraphLookupUnavailable:
        return QuestionAnswer("service_unavailable", "健康知识库暂时无法访问，请稍后再试。")

    return QuestionAnswer("insufficient_information", "当前知识库中没有足够的信息回答这个问题。")
