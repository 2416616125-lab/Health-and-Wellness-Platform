from dataclasses import replace
from functools import partial
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from health_qa.application.answers import QuestionAnswer
from health_qa.application.graph_qa import (
    answer_graph_question, is_graph_question, related_diseases_answer, reported_symptom_answer,
)
from health_qa.application.intent import direct_answer, entity_candidate, is_open_health_question
from health_qa.application.qa import (
    answer_literature_question,
    combine_answers,
    literature_query,
    split_combined_question,
    split_dependent_question,
    summarize_literature,
)
from health_qa.domain.health_graph import HealthGraphLookup, HealthGraphLookupUnavailable
from health_qa.domain.literature import LiteratureSearch, LiteratureSummarizer


class QuestionState(TypedDict):
    question: str
    entity_name: NotRequired[str]
    graph_question: NotRequired[str]
    literature_query: NotRequired[str]
    follow_up: NotRequired[str]
    searched_diseases: NotRequired[tuple[str, ...]]
    graph_answer: NotRequired[QuestionAnswer]
    literature_answer: NotRequired[QuestionAnswer]
    answer: NotRequired[QuestionAnswer]


# 解析旧版问法并返回 LangGraph 的 Command，指定状态更新以及下一查询节点。
def route_question(
    state: QuestionState, *, graph_lookup: HealthGraphLookup | None = None,
) -> Command[Literal["query_graph", "search_literature", "resolve_entity", "resolve_diseases", "__end__"]]:
    question = state["question"]
    quick_reply = direct_answer(question) or reported_symptom_answer(question, graph_lookup)
    if quick_reply is not None:
        return Command(update={"answer": quick_reply}, goto=END)
    dependent = split_dependent_question(question)
    if dependent is not None:
        symptom, follow_up = dependent
        return Command(update={"entity_name": symptom, "follow_up": follow_up}, goto="resolve_diseases")
    combined = split_combined_question(question)
    if combined is not None:
        graph_question, query = combined
        return Command(
            update={"graph_question": graph_question, "literature_query": query},
            goto=["query_graph", "search_literature"],
        )
    query = literature_query(question)
    if query is not None:
        return Command(update={"literature_query": query}, goto="search_literature")
    if is_graph_question(question):
        return Command(goto="query_graph")
    name = entity_candidate(question)
    if name is not None:
        return Command(update={"entity_name": name}, goto="resolve_entity")
    if is_open_health_question(question):
        return Command(update={"literature_query": question}, goto="search_literature")
    return Command(goto="query_graph")


# 把图谱查询、文献检索及可选总结装配成旧版工作流，返回编译后的图。
def build_qa_workflow(
    graph_lookup: HealthGraphLookup | None,
    literature: LiteratureSearch,
    summarizer: LiteratureSummarizer | None = None,
):
    # 判断名称对应的实体类型，返回直答、图谱查询或文献检索的跳转指令。
    def resolve_entity(state: QuestionState) -> Command[Literal["query_graph", "search_literature", "__end__"]]:
        name = state["entity_name"]
        try:
            if graph_lookup is None:
                raise HealthGraphLookupUnavailable
            kind = graph_lookup.find_entity_kind(name)
        except HealthGraphLookupUnavailable:
            answer = QuestionAnswer("service_unavailable", "健康知识库暂时无法访问，请稍后再试。")
            if is_open_health_question(state["question"]):
                return Command(
                    update={"graph_answer": answer, "literature_query": state["question"]},
                    goto="search_literature",
                )
            return Command(update={"answer": answer}, goto=END)

        if kind == "disease":
            return Command(update={"graph_question": f"什么是{name}？"}, goto="query_graph")
        if kind == "symptom":
            return Command(update={"graph_question": f"{name}对应哪些疾病？"}, goto="query_graph")
        if is_open_health_question(state["question"]):
            return Command(update={"literature_query": state["question"]}, goto="search_literature")
        return Command(goto="query_graph")

    # 根据症状先查关联疾病，返回候选限定的文献任务，或供合并答复的降级结果。
    def resolve_diseases(state: QuestionState) -> Command[Literal["search_literature", "compose_answer"]]:
        try:
            if graph_lookup is None:
                raise HealthGraphLookupUnavailable
            related = graph_lookup.find_diseases(state["entity_name"])
        except HealthGraphLookupUnavailable:
            graph = QuestionAnswer("service_unavailable", "健康知识库暂时无法访问，请稍后再试。")
        else:
            if related is not None and related.diseases:
                candidates = related.diseases[:3]
                follow_up = state["follow_up"]
                query = f"候选疾病：{'、'.join(candidates)}。文献问题：{follow_up}"
                return Command(
                    update={
                        "graph_answer": related_diseases_answer(related),
                        "literature_query": query,
                        "searched_diseases": candidates,
                    },
                    goto="search_literature",
                )
            graph = QuestionAnswer("insufficient_information", "知识库未找到与该症状关联的疾病。")

        document = QuestionAnswer("insufficient_information", "缺少候选疾病，无法继续检索相关文献。", [])
        return Command(update={"graph_answer": graph, "literature_answer": document}, goto="compose_answer")

    # 运行图谱问答并写入图谱结果，返回转向文献补查或结果合并的指令。
    def query_graph(state: QuestionState) -> Command[Literal["search_literature", "compose_answer"]]:
        question = state.get("graph_question", state["question"])
        answer = answer_graph_question(question, graph_lookup)
        if answer.status == "service_unavailable" and "literature_query" not in state:
            return Command(
                update={"graph_answer": answer, "literature_query": question}, goto="search_literature",
            )
        return Command(update={"graph_answer": answer}, goto="compose_answer")

    # 按状态中的文献查询语句检索，返回写入 literature_answer 的结果字典。
    def search_literature(state: QuestionState) -> dict[str, QuestionAnswer]:
        return {"literature_answer": answer_literature_question(state["literature_query"], literature)}

    # 根据已取回的图谱和文献结果组装正文，返回最终 answer 状态更新。
    def compose_answer(state: QuestionState) -> dict[str, QuestionAnswer]:
        graph = state.get("graph_answer")
        document = state.get("literature_answer")
        if graph is None:
            document = state["literature_answer"]
            if document.status != "ok" and is_graph_question(state["literature_query"]):
                graph = answer_graph_question(state["literature_query"], graph_lookup)
                return {"answer": combine_answers(graph, document)}
            return {"answer": replace(document, origin="literature")}
        candidates = state.get("searched_diseases")
        if document is not None and candidates:
            document = replace(document, answer=f"用于检索的候选疾病：{'、'.join(candidates)}。\n{document.answer}")
        if document is not None:
            return {"answer": combine_answers(graph, document)}
        return {"answer": replace(graph, origin=graph.origin or "graph")}

    workflow = (
        StateGraph(QuestionState)
        .add_node("route_question", partial(route_question, graph_lookup=graph_lookup))
        .add_node("resolve_entity", resolve_entity)
        .add_node("resolve_diseases", resolve_diseases)
        .add_node("query_graph", query_graph)
        .add_node("search_literature", search_literature)
        .add_node("compose_answer", compose_answer, defer=True)
        .add_edge(START, "route_question")
        .add_edge("compose_answer", END)
    )
    if summarizer is None:
        workflow.add_edge("search_literature", "compose_answer")
    else:
        # 对已检索的文献答案执行可选总结，返回更新后的 literature_answer。
        def summarize(state: QuestionState) -> dict[str, QuestionAnswer]:
            result = summarize_literature(state["literature_query"], state["literature_answer"], summarizer)
            return {"literature_answer": result}

        workflow.add_node("summarize_literature", summarize)
        workflow.add_edge("search_literature", "summarize_literature")
        workflow.add_edge("summarize_literature", "compose_answer")
    return workflow.compile()
