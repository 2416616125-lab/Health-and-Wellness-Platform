import re

from health_qa.application.answers import QuestionAnswer
from health_qa.application.graph_qa import SYMPTOM_QUESTION, is_graph_question
from health_qa.application.intent import is_open_health_question
from health_qa.domain.literature import (
    LiteratureSearch,
    LiteratureSearchUnavailable,
    LiteratureSummarizer,
    LiteratureSummaryUnavailable,
)


LITERATURE_PREFIX = re.compile(r"(?:查文献|检索文献|文献检索)\s*[：:]")
LITERATURE_QUESTION = re.compile(
    r"(?:请问[，,\s]*)?(?:"
    r"这(?:项研究|篇论文|篇文献)"
    r"|(?:根据|依据)(?:现有|已有)?(?:文献|论文|研究)"
    r"|(?:有没有|有哪些|是否有).+(?:的研究|的论文|的文献)[呢吗？?。！!]*$)"
)
QUESTION_SEPARATOR = re.compile(r"[？?。；;\n]+|[，,]\s*(?=(?:另外|并且|同时|再|也请))")
FOLLOW_UP = re.compile(r"^(?:另外|并且|同时|再|也请)[，,\s]*")
FIRST_LOOKUP = re.compile(r"^(?:请)?先(?:查(?:询)?(?:一下)?|看看)?[，,\s]*")
NEXT_LOOKUP = re.compile(r"^(?:再|然后|接着)[，,\s]*")
RELATED_DIAGNOSES = re.compile(r"这些(?:候选)?(?:疾病|病)|候选疾病|其中|它们")
LITERATURE_TERMS = re.compile(r"文献|研究|论文")


# 识别旧版“先查症状候选再检索文献”的问法，返回症状名与文献子问，未匹配返回 None。
def split_dependent_question(question: str) -> tuple[str, str] | None:
    for separator in QUESTION_SEPARATOR.finditer(question):
        first = FIRST_LOOKUP.sub("", question[:separator.start()].strip(), count=1)
        symptom = SYMPTOM_QUESTION.fullmatch(first)
        second = question[separator.end():].strip()
        follow_up = NEXT_LOOKUP.match(second)
        if symptom and follow_up and RELATED_DIAGNOSES.search(second) and LITERATURE_TERMS.search(second):
            return symptom["symptom"], second[follow_up.end():].strip()
    return None


# 提取明确的文献请求或可作为文献查询的开放健康问题，返回查询文本或 None。
def literature_query(question: str) -> str | None:
    prefix = LITERATURE_PREFIX.match(question)
    if prefix:
        return question[prefix.end():].strip()
    if LITERATURE_QUESTION.match(question):
        return question
    return None


# 从旧版组合问句拆出图谱问题及文献查询，可要求文献意图明确。
def split_combined_question(question: str, *, explicit_literature_only: bool = False) -> tuple[str, str] | None:
    find_query = literature_query if explicit_literature_only else combined_literature_query
    for separator in QUESTION_SEPARATOR.finditer(question):
        first = question[:separator.start()].strip()
        second = FOLLOW_UP.sub("", question[separator.end():].strip(), count=1)
        if is_graph_question(first):
            query = find_query(second)
            if query:
                return first, query
        if is_graph_question(second):
            query = find_query(first)
            if query:
                return second, query
    return None


# 提取可交给组合流程的文献查询文本；当前问题不适用时返回 None。
def combined_literature_query(question: str) -> str | None:
    query = literature_query(question)
    if query is not None:
        return query
    if is_open_health_question(question) and not is_graph_question(question):
        return question
    return None


# 合并两路答复与证据，并据两路状态确定最终状态。
def combine_answers(graph: QuestionAnswer, literature: QuestionAnswer) -> QuestionAnswer:
    statuses = {graph.status, literature.status}
    if "ok" in statuses:
        status = "ok"
    elif "service_unavailable" in statuses:
        status = "service_unavailable"
    else:
        status = "insufficient_information"

    return QuestionAnswer(
        status,
        f"【知识图谱】\n{graph.answer}\n\n【文献】\n{literature.answer}",
        literature.sources,
        origin="combined",
        graph_sources=graph.graph_sources,
    )


# 用检索器取得文献片段，返回带引用的结果；区分空查询、无结果和依赖故障。
def answer_literature_question(query: str, literature: LiteratureSearch) -> QuestionAnswer:
    if not query:
        return QuestionAnswer("insufficient_information", "请在「查文献：」后输入要检索的问题。", [])

    try:
        sources = literature.search(query)
    except LiteratureSearchUnavailable:
        return QuestionAnswer("service_unavailable", "文献检索暂时不可用，请稍后再试。", [])
    if not sources:
        return QuestionAnswer("insufficient_information", "当前文献索引中没有可返回的片段。", [])
    return QuestionAnswer("ok", f"找到 {len(sources)} 个文献片段，详见来源和 PDF 页码。", sources)


# 请模型根据文献结果总结，返回保留原始来源的摘要答复或降级提示。
def summarize_literature(
    query: str, result: QuestionAnswer, summarizer: LiteratureSummarizer
) -> QuestionAnswer:
    if not result.sources:
        return result
    try:
        summary = summarizer.summarize(query, result.sources)
    except LiteratureSummaryUnavailable:
        return QuestionAnswer("ok", "文献已检索到，摘要暂不可用。可查看下方原文片段。", result.sources)
    if summary is None:
        return QuestionAnswer(
            "insufficient_information",
            "检索到的文献片段缺少足够依据，无法回答这个问题。",
            result.sources,
        )
    return QuestionAnswer("ok", summary, result.sources)
