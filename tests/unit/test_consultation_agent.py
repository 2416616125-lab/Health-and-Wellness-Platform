import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from neo4j.exceptions import ServiceUnavailable

from health_qa.application.agents.consultation_agent import (
    MAX_TOOL_CALLS, ConsultationModelUnavailable, build_consultation_agent,
)
from health_qa.application.agents.consultation_tools import consultation_tools
from health_qa.application.consultation_memory import ConsultationMemory
from tests.support.memory import MemoryStore
from health_qa.application.hybrid_retrieval import HybridLiteratureSearch, HybridResult
from health_qa.application.question_reuse import QuestionReuse
from health_qa.domain.faq import FAQEntry
from health_qa.domain.health_graph import (
    DiseaseChecks, DiseaseComplications, DiseaseDepartments, DiseaseDrugs, DiseaseFoods, DiseaseSymptoms, DrugDiseases, DrugProducers, FoodDiseases, HealthGraphLookupUnavailable,
    SymptomDiseases,
)
from health_qa.domain.literature import LiteratureSearchUnavailable, Passage, PassageMatch
from health_qa.interfaces.api.health import status_router
from health_qa.interfaces.api.qa import router


def tool_call(call_id, tool_name, **arguments):
    return {"id": call_id, "name": tool_name, "args": arguments}


def final(kind, **fields):
    return AIMessage(content=json.dumps({"kind": kind, **fields}, ensure_ascii=False))


class ConsultationAgentTest(unittest.TestCase):
    def setUp(self):
        self.graph = Mock()
        self.graph.find_diseases.return_value = SymptomDiseases("甲症状", ("真实候选",))
        self.graph.list_drug_names.return_value = ()
        self.literature = Mock()
        self.literature.search.return_value = [PassageMatch(Passage("paper", "样例.pdf", 2, "使用问卷。"), 0.9)]
        self.model = Mock()
        self.bound = self.model.bind_tools.return_value
        app = FastAPI()
        self.app = app
        app.include_router(router)
        app.state.qa_agent_enabled = True
        app.state.graph_lookup = self.graph
        app.state.consultation_memory = ConsultationMemory(MemoryStore())
        app.state.question_reuse = QuestionReuse()
        app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), graph_lookup=self.graph,
        )
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def ask(self, question="请查资料", session=None):
        payload = {"question": question}
        if session is not None:
            payload["session_id"] = str(session)
        return self.client.post("/api/v1/qa", json=payload)

    def route_with(self, router, *, faq=None):
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature, faq), retrieval_routing=router,
            graph_lookup=self.graph,
        )

    def test_agent_selects_one_of_three_available_sources(self):
        passage = Passage("faq", "样例.pdf", 2, "样例说明了生活作息的常见问题。")
        faq = Mock()
        faq.search.return_value = [FAQEntry("常见问题", passage.text, (), (), "一般咨询", passage)]
        cases = (
            ("graph", tool_call("lookup", "lookup_symptom_diseases", symptom="甲症状"), "G1"),
            ("literature", tool_call("search", "search_literature", query="问卷"), "1"),
            ("faq", tool_call("faq", "search_faq", query="作息"), "1"),
        )
        for route, call, citation in cases:
            with self.subTest(route=route):
                self.model.reset_mock()
                self.graph.reset_mock()
                self.literature.reset_mock()
                faq.reset_mock()

                def classify(_prompt, payload):
                    self.bound.invoke.assert_not_called()
                    self.graph.find_diseases.assert_not_called()
                    self.literature.search.assert_not_called()
                    faq.search.assert_not_called()
                    self.assertEqual(json.loads(payload)["question"], "请核对这项资料")
                    return json.dumps({"intent": "other"})

                router = Mock(side_effect=classify)
                self.route_with(router, faq=faq)
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[call]),
                    final("answer", points=[{"text": "样例答复。", "citations": [citation]}]),
                ]
                body = self.ask("请核对这项资料").json()
                self.assertEqual(body["status"], "ok")
                self.assertIn(f"[{citation}]", body["answer"])
                router.assert_called_once()
                self.assertEqual(body["origin"], route)
                self.assertTrue({"query_health_graph", "search_literature", "search_faq"} <=
                                {tool.name for tool in self.model.bind_tools.call_args.args[0]})
                self.assertEqual(self.graph.find_diseases.call_count, int(route == "graph"))
                self.assertEqual(self.literature.search.call_count, int(route == "literature"))
                self.assertEqual(faq.search.call_count, int(route == "faq"))

    def test_dependent_search_rejects_same_round_request_and_accepts_observed_candidate(self):
        router = Mock(return_value='{"uses_graph_results":true}')
        self.route_with(router)
        graph_point = {"text": "图谱包含真实候选。", "citations": ["G1"]}
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("graph", "lookup_symptom_diseases", symptom="甲症状"),
                tool_call("early", "search_literature", query="睡眠质量"),
            ]),
            AIMessage(content="", tool_calls=[tool_call(
                "literature", "search_literature", query="睡眠质量", candidate_diseases=["真实候选"],
            )]),
            final("answer", points=[graph_point, {"text": "研究使用问卷。", "citations": ["1"]}]),
        ]
        body = self.ask("先查甲症状的关联疾病，再查候选疾病与睡眠的研究").json()
        self.assertEqual(body["origin"], "combined")
        self.assertIn("[G1]", body["answer"])
        self.assertIn("[1]", body["answer"])
        self.literature.search.assert_called_once_with("候选疾病：真实候选。文献问题：睡眠质量")
        self.assertEqual(self.bound.invoke.call_args_list[1].args[0][-1].status, "error")
        router.assert_called_once()

    def test_product_clarification_is_rechecked_for_an_implicit_candidate_comparison(self):
        names = tuple(f"测试药{i:02}" for i in range(1, 20))
        self.graph.find_drugs.return_value = DiseaseDrugs("高血压", names, len(names))
        self.literature.search.return_value = []

        def route(prompt, payload):
            if "复核执行模型" in prompt:
                return '{"comparison":{"entity":"高血压","operation":"related_drugs","criterion":"哪种副作用最小"}}'
            return '{"intent":"other"}'

        self.route_with(route)
        self.bound.invoke.return_value = final("clarify", clarification_topic="product", message="请提供产品名称")
        result = self.ask("治疗高血压的药里，哪种副作用最小？").json()
        self.graph.find_drugs.assert_called_once_with("高血压", limit=30)
        requests = [call.args[0] for call in self.literature.search.call_args_list]
        self.assertEqual(len(requests), 2)
        self.assertEqual([tuple(name for name in names if name in query) for query in requests], [names[:10], names[10:]])
        self.assertEqual(result["status"], "insufficient_information")
        self.assertIn("比较", result["answer"])
        self.assertEqual(result["graph_sources"][0]["values"], list(names))

    def test_scoped_comparison_requires_a_reviewed_comparative_answer(self):
        self.graph.find_checks.return_value = DiseaseChecks("甲病", ("检查甲", "检查乙"))
        quote = "在该虚构研究和相同观察条件下，检查甲的准确率高于检查乙。"
        self.literature.search.return_value = [PassageMatch(Passage("paper", "测试.pdf", 1, quote), 1.0)]
        route = Mock(return_value='{"comparison":{"entity":"甲病","operation":"checks","criterion":"哪项准确率高"}}')
        reviewer = Mock()
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
            retrieval_routing=route, graph_lookup=self.graph,
        )
        for citation, excerpt, comparison_point, status in (
            ("G1", "检查甲", None, "insufficient_information"),
            ("G1", "检查甲", 1, "insufficient_information"),
            ("1", quote, 1, "ok"),
        ):
            with self.subTest(citation=citation, comparison_point=comparison_point):
                point = {"text": excerpt, "citations": [citation]}
                self.bound.invoke.return_value = final("answer", points=[point])
                review = {"supported": [{"point": 1, "quotes": [{"citation": citation, "quote": excerpt}]}]}
                if comparison_point:
                    review["comparison_point"] = comparison_point
                reviewer.return_value = json.dumps(review)
                response = self.ask("甲病相关的检查里，哪项准确率高？").json()
                observed = self.bound.invoke.call_args.args[0]
                self.assertEqual([m.type for m in observed][-4:], ["ai", "tool", "ai", "tool"])
                self.assertIn("检查甲、检查乙", self.literature.search.call_args.args[0])
                self.assertEqual(json.loads(reviewer.call_args.args[1])["comparison"]["candidates"], ["检查甲", "检查乙"])
                self.assertEqual(response["status"], status)

    def test_comparison_uses_verified_evidence_when_one_retrieval_component_is_degraded(self):
        self.graph.find_checks.return_value = DiseaseChecks("甲病", ("检查甲", "检查乙"))
        quote = "在相同的观察条件下，检查甲的准确率高于检查乙。"
        passage = PassageMatch(Passage("paper", "研究.pdf", 1, quote), 1.0)
        hybrid = Mock()
        hybrid.retrieve.return_value = HybridResult([passage], [], [passage], [passage], ("dense",), {})
        route = Mock(return_value='{"comparison":{"entity":"甲病","operation":"checks","criterion":"哪项准确率高"}}')
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "1", "quote": quote}]},
        ], "comparison_point": "1"}))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature, hybrid=hybrid), reviewer,
            retrieval_routing=route, graph_lookup=self.graph,
        )
        self.bound.invoke.return_value = final("answer", points=[{"text": quote, "citations": ["1"]}])

        body = self.ask("甲病有哪些检查，其中哪项准确率高？").json()

        self.assertEqual(body["status"], "ok")
        self.assertIn(quote + "[1]", body["answer"])
        reviewer.assert_called_once()

    def test_actual_product_clarification_can_still_end_after_recheck(self):
        route = Mock(return_value='{"intent":"other"}')
        self.route_with(route)
        self.bound.invoke.return_value = final("clarify", clarification_topic="product", message="请提供产品名称")
        response = self.ask("想查某个药的成分。").json()
        self.assertEqual(response["status"], "clarification_required")
        self.assertEqual(route.call_count, 2)
        self.graph.find_drugs.assert_not_called()
        self.literature.search.assert_not_called()

    def test_direct_graph_rewrite_uses_original_and_verified_lookup_name(self):
        for raw, standard, operation, method, evidence in (
            ("拉肚子", "腹泻", "related_drugs", "find_drugs", DiseaseDrugs("腹泻", ("示例药品",), 1)),
            ("口语病名", "标准病名", "complications", "find_complications", DiseaseComplications("标准病名", ("示例并发症",))),
        ):
            with self.subTest(operation=operation):
                self.route_with(Mock(return_value=json.dumps({"direct_graph": {
                    "entity": raw, "query": standard, "operation": operation,
                }}, ensure_ascii=False)))
                lookup = getattr(self.graph, method)
                lookup.reset_mock()
                lookup.side_effect = [None, evidence]
                self.bound.invoke.return_value = final("clarify", clarification_topic="symptom", message="不明确")
                question = "拉肚子可以吃什么药缓解" if operation == "related_drugs" else "口语病名有哪些并发症？"
                result = self.ask(question).json()
                self.assertEqual(result["status"], "ok")
                self.assertEqual([call.args[0] for call in lookup.call_args_list], [raw, standard])
                self.assertEqual(result["graph_sources"][0]["entity"], standard)
                self.assertIn(raw, result["graph_sources"][0]["note"])
        self.bound.invoke.assert_not_called()

    def test_symptom_clarification_rechecks_a_colloquial_graph_query_after_the_wrong_lookup(self):
        question = "拉肚子可以吃什么药缓解"
        rechecked = json.dumps({"direct_graph": {
            "entity": "拉肚子", "query": "腹泻", "operation": "related_drugs",
        }}, ensure_ascii=False)
        self.graph.find_drugs.side_effect = [None, DiseaseDrugs("腹泻", ("示例药品",), 1)]
        clarify = final("clarify", clarification_topic="symptom", message="不明确")
        for first_plan, model_replies in (
            ('{"intent":"other"}', [clarify]),
            (ConsultationModelUnavailable(), [
                AIMessage(content="", tool_calls=[tool_call("wrong", "lookup_symptom_diseases", symptom="拉肚子")]), clarify,
            ]),
        ):
            with self.subTest(first_plan=first_plan):
                self.graph.find_drugs.side_effect = [None, DiseaseDrugs("腹泻", ("示例药品",), 1)]
                router = Mock(side_effect=[first_plan, rechecked])
                self.route_with(router)
                self.bound.invoke.side_effect = model_replies

                result = self.ask(question).json()

                self.assertEqual(router.call_count, 2)
                self.assertEqual(result["status"], "ok")
                self.assertEqual([record["values"] for record in result["graph_sources"]], [["示例药品"]])
                self.assertIn("医生或药师", result["answer"])

    def test_direct_graph_rewrite_preserves_exact_matches_and_requires_a_graph_hit(self):
        router = Mock(return_value=json.dumps({"direct_graph": {
            "entity": "原话病名", "query": "候选病名", "operation": "complications",
        }}, ensure_ascii=False))
        self.route_with(router)
        self.graph.find_complications.return_value = DiseaseComplications("原话病名", ("并发症甲",))
        result = self.ask("原话病名有哪些并发症？").json()
        self.assertEqual(result["graph_sources"][0]["entity"], "原话病名")
        self.graph.find_complications.assert_called_once_with("原话病名")

        self.graph.find_complications.return_value = None
        self.bound.invoke.return_value = final("clarify", clarification_topic="disease", message="不明确")
        result = self.ask("原话病名有哪些并发症？").json()
        self.assertEqual(result["status"], "clarification_required")
        self.assertIsNone(result.get("graph_sources"))
        self.assertEqual(router.call_count, 2)

    def test_complication_observation_drives_the_next_search(self):
        question = "糖尿病的并发症有哪些？这些并发症平时该怎么护理？"
        published = FAQEntry("护理常见问题", "有已发布的护理资料。", (), (), "一般咨询",
                             Passage("faq", "问答出处.pdf", 2, "有已发布的护理资料。"))
        faq = Mock()
        faq.search.return_value = [published]
        router = Mock(return_value='{"intent":"other","uses_graph_results":true}')
        self.route_with(router, faq=faq)

        def next_action(messages):
            last = messages[-1]
            if isinstance(last, HumanMessage):
                self.assertEqual(last.content, question)
                return AIMessage(content="", tool_calls=[
                    tool_call("complications", "query_health_graph", entity="糖尿病", operation="complications"),
                ])
            self.assertIsInstance(last, ToolMessage)
            observed = json.loads(last.content)
            if last.tool_call_id == "complications":
                faq.search.assert_not_called()
                self.literature.search.assert_not_called()
                self.assertEqual(observed["relation"], "acompany_with")
                name = "search_faq" if "测试对象乙" in observed["values"] else "search_literature"
                return AIMessage(content="", tool_calls=[
                    tool_call("care", name, query="日常护理", graph_citation=observed["citation"]),
                ])
            self.assertEqual(last.tool_call_id, "care")
            rows = observed.get("entries") or observed["passages"]
            return final("answer", points=[
                {"text": "查到了并发症关联。", "citations": ["G1"]},
                {"text": rows[0]["text"], "citations": [rows[0]["citation"]]},
            ])

        self.bound.invoke.side_effect = next_action
        cases = [("测试对象甲", self.literature.search), ("测试对象乙", faq.search)]
        for returned, expected_search in cases:
            with self.subTest(returned=returned):
                self.literature.reset_mock()
                faq.reset_mock()
                self.graph.find_complications.return_value = DiseaseComplications("糖尿病", (returned,))
                body = self.ask(question).json()
                self.assertEqual(body["status"], "ok")
                self.assertEqual(body["origin"], "combined")
                self.assertEqual(body["graph_sources"][0]["values"], [returned])
                self.assertIn("[G1]", body["answer"])
                self.assertIn("[1]", body["answer"])
                expected_search.assert_called_once()
                query = expected_search.call_args.args[0]
                self.assertIn("糖尿病", query)
                self.assertIn(returned, query)
                self.assertIn("日常护理", query)
                self.assertEqual(faq.search.call_count + self.literature.search.call_count, 1)

    def test_drug_producer_multihop_preserves_all_first_hop_drugs_and_source_quality(self):
        route = Mock(return_value='{"uses_graph_results":true}')
        self.route_with(route)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("drugs", "query_health_graph", entity="感冒", operation="related_drugs")]),
            AIMessage(content="", tool_calls=[tool_call("producers", "lookup_drug_producers", graph_citation="G1")]),
            final("answer", points=[{"text": "药品乙只有候选简称，药品丙厂商资料不足。", "citations": ["G1","G3"]}]),
        ]
        self.graph.find_drugs.return_value = DiseaseDrugs("感冒", ("药品甲", "药品乙", "药品丙"), 3)
        self.graph.find_producers_for_drugs.return_value = {
            "药品甲": DrugProducers("药品甲", ("样例厂商", "药品甲")),
            "药品乙": DrugProducers("药品乙", (), ("待核对简称",)),
        }
        response = self.ask("感冒要吃什么药？这些药都是什么厂商生产的？")
        body = response.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["graph_sources"][0]["values"], ["药品甲", "药品乙", "药品丙"])
        self.assertEqual(body["graph_sources"][1]["values"], ["样例厂商"])
        self.assertIn("候选简称", body["answer"])
        self.assertIn("药品丙", body["answer"])
        self.assertIn("厂商资料不足", body["answer"])
        self.graph.find_drugs.assert_called_once_with("感冒", limit=30)
        self.graph.find_producers_for_drugs.assert_called_once_with(("药品甲", "药品乙", "药品丙"))
        route.assert_called_once()
        self.assertEqual(self.bound.invoke.call_count, 3)
        self.assertIn("药品丙", self.bound.invoke.call_args_list[1].args[0][-1].content)

    def test_recognized_producer_query_runs_both_hops_without_model_tool_selection(self):
        self.route_with(Mock(return_value='{"intent":"other","producer_disease":"甲病"}'))
        self.graph.find_drugs.return_value = DiseaseDrugs("甲病", ("制剂甲", "制剂乙"), 2)
        self.graph.find_producers_for_drugs.return_value = {"制剂甲": DrugProducers("制剂甲", (), ("厂商简称",))}
        answer = self.ask("甲病有哪些关联药品？它们分别是哪个厂家生产的？").json()
        self.assertEqual(answer["status"], "ok")
        self.graph.find_drugs.assert_called_once_with("甲病", limit=30)
        self.graph.find_producers_for_drugs.assert_called_once_with(("制剂甲", "制剂乙"))
        self.bound.invoke.assert_not_called()
        self.assertEqual(answer["graph_sources"][1]["producer_status"], "candidate")
        self.assertIn("厂商候选简称", answer["answer"])
        self.assertIn("资料不足", answer["answer"])
        self.assertIn("[G1]", answer["answer"])
        self.assertIn("[G2]", answer["answer"])

    def test_related_producers_recovers_before_product_clarification_or_model_failure(self):
        self.route_with(Mock(return_value='{"intent":"other","uses_graph_results":true}'))
        self.graph.find_drugs.return_value = DiseaseDrugs("感冒", ("制剂甲", "制剂乙"), 2)
        self.graph.find_producers_for_drugs.return_value = {"制剂甲": DrugProducers("制剂甲", ("厂商甲",))}
        malformed = AIMessage(content="", invalid_tool_calls=[{
            "id": "bad", "name": "query_health_graph", "args": "{", "error": "invalid JSON",
        }])
        for responses in (
            [final("clarify", message="请提供药品全名", clarification_topic="product")],
            [malformed, ConsultationModelUnavailable()],
            [
                AIMessage(content="", tool_calls=[tool_call(
                    "related", "query_health_graph", entity="感冒", operation="related_drugs",
                )]),
                final("answer", points=[{"text": "库内药品关联包括制剂甲。", "citations": ["G1"]}]),
            ],
        ):
            with self.subTest(attempts=len(responses)):
                self.graph.reset_mock()
                self.bound.invoke.side_effect = responses
                result = self.ask("感冒要吃什么药？这些药都是什么厂商生产的？").json()
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["graph_sources"][1]["entity"], "制剂甲")
                self.graph.find_drugs.assert_called_once_with("感冒", limit=30)
                self.graph.find_producers_for_drugs.assert_called_once_with(("制剂甲", "制剂乙"))

    def test_recognized_producer_query_preserves_drug_list_if_second_hop_fails(self):
        self.route_with(Mock(return_value='{"intent":"other","producer_disease":"甲病"}'))
        self.graph.find_drugs.return_value = DiseaseDrugs("甲病", ("制剂甲",), 42)
        self.graph.find_producers_for_drugs.side_effect = HealthGraphLookupUnavailable()
        result = self.ask("甲病的相关药品有哪些？这些药的厂家是哪些？").json()
        self.assertEqual(result["status"], "service_unavailable")
        self.assertEqual(result["graph_sources"][0]["values"], ["制剂甲"])
        self.assertIn("本次核对前 1 项", result["answer"])
        self.assertIn("厂商资料查询暂不可用", result["answer"])

    def test_semantic_drug_producer_route_distinguishes_empty_data_and_failed_second_hop(self):
        route = Mock(return_value='{"uses_graph_results":true}')
        self.route_with(route)
        self.graph.find_drugs.return_value = DiseaseDrugs("感冒", ("药品甲",), 31)
        self.graph.find_producers_for_drugs.side_effect = [{}, HealthGraphLookupUnavailable()]
        question = "以感冒的图谱关联药品为起点，按药品逐个追溯生产企业。"
        for status in ("insufficient_information", "service_unavailable"):
            with self.subTest(status=status):
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("drugs", "query_health_graph", entity="感冒", operation="related_drugs")]),
                    AIMessage(content="", tool_calls=[tool_call("producers", "lookup_drug_producers", graph_citation="G1")]),
                    final("insufficient", message="厂商资料缺失"),
                ]
                body = self.ask(question).json()
                self.assertEqual(body["status"], status)
                self.assertEqual(body["graph_sources"][0]["values"], ["药品甲"])
                self.assertEqual(body["graph_sources"][0]["total"], 31)
                self.assertIn("本次列出前 1 项", self.bound.invoke.call_args_list[-2].args[0][-1].content)
        self.assertEqual(route.call_count, 2)
        self.assertEqual(self.bound.invoke.call_count, 6)

    def test_empty_first_hop_skips_manufacturers_and_runs_independent_question(self):
        route = Mock(return_value=json.dumps({"steps": [
            {"id": 1, "question": "甲病收录了哪些药，分别出自哪家", "uses_graph_results": True},
            {"id": 2, "question": "核对乙病有哪些症状"},
        ]}, ensure_ascii=False))
        self.route_with(route)
        self.graph.find_drugs.return_value = None
        self.graph.find_symptoms.return_value = DiseaseSymptoms("乙病", ("发热",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("drug", "query_health_graph", entity="甲病", operation="related_drugs")]),
            final("insufficient", message="无关联药品"),

            AIMessage(content="", tool_calls=[tool_call("symptoms", "query_health_graph", operation="symptoms", entity="乙病")]),
            final("answer", points=[{"text": "乙病的关联症状包括发热。", "citations": ["G1"]}]),
        ]
        body = self.ask("甲病收录了哪些药，分别出自哪家？另外核对乙病有哪些症状").json()
        self.assertEqual(body["status"], "insufficient_information")
        self.assertIn("现有资料不足", body["answer"])
        self.assertIn("乙病的关联症状包括发热。[G1]", body["answer"])
        self.assertEqual(body["graph_sources"][0]["entity"], "乙病")
        self.graph.find_producers_for_drugs.assert_not_called()
        route.assert_called_once()

    def test_independent_questions_on_same_route_keep_separate_citations(self):
        route = Mock(return_value=json.dumps({"steps": [
            {"id": 1, "question": "甲病有哪些症状"},
            {"id": 2, "question": "乙病有哪些症状"},
        ]}, ensure_ascii=False))
        self.route_with(route)
        self.graph.find_symptoms.side_effect = [DiseaseSymptoms("甲病", ("发热",)), DiseaseSymptoms("乙病", ("咳嗽",))]
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("same-id", "query_health_graph", operation="symptoms", entity="甲病")]),
            final("answer", points=[{"text": "甲病的关联症状包括发热。", "citations": ["G1"]}]),
            AIMessage(content="", tool_calls=[tool_call("same-id", "query_health_graph", operation="symptoms", entity="乙病")]),
            final("answer", points=[{"text": "乙病的关联症状包括咳嗽。", "citations": ["G1"]}]),
        ]
        body = self.ask("甲病有哪些症状？乙病有哪些症状？").json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("甲病的关联症状包括发热。[G1]", body["answer"])
        self.assertIn("乙病的关联症状包括咳嗽。[G2]", body["answer"])
        self.assertEqual([(item["id"], item["entity"]) for item in body["graph_sources"]], [("G1", "甲病"), ("G2", "乙病")])
        route.assert_called_once()

    def test_compound_disease_lookup_recovers_when_model_returns_invalid_json(self):
        fixed_graph = Mock()
        route = Mock(side_effect=[
            '{"intent":"other"}',
            json.dumps({"direct_graph": {"entity": "示例疾病", "operation": "complications"}}),
        ])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), graph_lookup=self.graph,
            retrieval_routing=route, fallback_graph_lookup=fixed_graph,
        )
        self.bound.invoke.return_value = AIMessage(content="暂不能直接作答，请查阅资料。")
        for name, drugs in (("Example综合征", ()), ("示例疾病", ("示例药品",))):
            with self.subTest(name=name):
                fixed_graph.reset_mock()
                fixed_graph.find_complications.return_value = DiseaseComplications(name, ("示例并发症",))
                fixed_graph.find_drugs.return_value = DiseaseDrugs(name, drugs, len(drugs)) if drugs else None

                body = self.ask(f"{name}有什么并发症？要吃什么药？").json()

                fixed_graph.find_complications.assert_called_once_with(name)
                fixed_graph.find_drugs.assert_called_once_with(name)
                self.assertEqual(body["status"], "ok" if drugs else "insufficient_information")
                self.assertIn("示例并发症。[G1]", body["answer"])
                if drugs:
                    self.assertIn("示例药品。[G2]", body["answer"])
                    self.assertIn("医生或药师", body["answer"])
                else:
                    self.assertIn("暂未查到", body["answer"])
                    self.assertIn("关联药品", body["answer"])
        self.graph.find_complications.assert_not_called()
        self.graph.find_drugs.assert_not_called()

    def test_independent_disease_graph_steps_use_the_same_anchored_entity(self):
        fixed_graph = Mock()
        name = "示例疾病"
        route = Mock(return_value=json.dumps({"steps": [
            {"id": 1, "question": f"{name}有什么并发症", "direct_graph": {"entity": name, "operation": "complications"}},
            {"id": 2, "question": "相关药品有哪些", "direct_graph": {"entity": name, "operation": "related_drugs"}},
        ]}))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), graph_lookup=self.graph,
            retrieval_routing=route, fallback_graph_lookup=fixed_graph,
        )
        fixed_graph.find_complications.return_value = None
        fixed_graph.find_drugs.return_value = DiseaseDrugs(name, ("示例药品",), 1)
        self.bound.invoke.return_value = AIMessage(content="")

        body = self.ask(f"{name}有什么并发症？相关药品有哪些？").json()

        self.assertEqual(body["status"], "insufficient_information")
        self.assertIn("暂未查到", body["answer"])
        self.assertIn("示例药品。[G1]", body["answer"])
        self.bound.invoke.assert_not_called()

    def test_independent_review_failure_is_reported_as_partial_when_another_step_is_verified(self):
        quote = "随访时间为十二周。"
        route = Mock(return_value=json.dumps({"steps": [
            {"id": 1, "question": "报告的随访时间"}, {"id": 2, "question": "乙病的症状有哪些"},
        ]}, ensure_ascii=False))
        self.literature.search.return_value = [PassageMatch(Passage("paper", "报告.pdf", 1, quote), 1.0)]
        self.graph.find_symptoms.return_value = DiseaseSymptoms("乙病", ("示例表现",))
        reviewer = Mock(side_effect=[
            json.dumps({"supported": [{"point": 1, "quotes": [{"citation": "1", "quote": quote}]}]}),
            ConsultationModelUnavailable(),
        ])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer, retrieval_routing=route,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("literature", "search_literature", query="随访时间")]),
            final("answer", points=[{"text": quote, "citations": ["1"]}]),
            AIMessage(content="", tool_calls=[tool_call("graph", "query_health_graph", entity="乙病", operation="symptoms")]),
            final("answer", points=[{"text": "所有人都会出现该症状。", "citations": ["G1"]}]),
        ]

        body = self.ask("报告的随访时间？乙病的症状有哪些？").json()

        self.assertEqual(body["review_status"], "partial")
        self.assertIn(quote + "[1]", body["answer"])
        self.assertIn("证据核查暂不可用", body["answer"])
        self.assertNotIn("所有人都会出现", body["answer"])

    def test_shared_product_questions_run_both_independent_graph_operations(self):
        drug = "示例片"
        question = "示例片涉及哪些疾病？那它是哪家公司生产的？"
        route = Mock(return_value=json.dumps({
            "shared_product": {"name": drug},
            "steps": [
                {"id": 1, "question": "示例片涉及哪些疾病", "graph_operation": "diseases_for_drug"},
                {"id": 2, "question": "那它是哪家公司生产的", "graph_operation": "producers"},
            ],
        }, ensure_ascii=False))
        self.route_with(route)
        self.graph.list_drug_names.return_value = (drug,)
        self.graph.find_diseases_by_drug.return_value = DrugDiseases(drug, ("示例疾病",), 1)
        self.graph.find_producers.return_value = DrugProducers(drug, ("示例制药公司",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call(
                "first", "query_health_graph", entity=drug, operation="diseases_for_drug",
            )]),
            final("answer", points=[{"text": "示例片与示例疾病有关联。", "citations": ["G1"]}]),
        ]

        body = self.ask(question).json()

        self.graph.find_diseases_by_drug.assert_called_once_with(drug)
        self.graph.find_producers.assert_called_once_with(drug)
        self.graph.find_producers_for_drugs.assert_not_called()
        self.assertEqual([record["id"] for record in body["graph_sources"]], ["G1", "G2"])
        self.assertIn("示例制药公司", body["answer"])

        self.graph.find_diseases_by_drug.return_value = None
        self.graph.find_producers.reset_mock()
        body = self.ask(question).json()
        self.graph.find_producers.assert_called_once_with(drug)
        self.assertEqual(body["status"], "insufficient_information")
        self.assertEqual([record["relation"] for record in body["graph_sources"]], ["drugs_of"])
        self.assertIn("示例制药公司", body["answer"])

    def test_unverified_manufacturer_dependency_is_rejected_before_retrieval(self):
        route = Mock(return_value='{"uses_graph_results":true}')
        self.route_with(route)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("premature", "lookup_drug_producers", graph_citation="G1")]),
            final("insufficient", message="目前缺少可核实的资料。"),
        ]
        response = self.ask("感冒关联哪些药，这些药由谁生产？")
        self.assertEqual(response.json()["status"], "insufficient_information")
        self.graph.find_drugs.assert_not_called()
        self.graph.find_producers_for_drugs.assert_not_called()
        route.assert_called_once()

    def test_personal_drug_producer_multihop_still_stops_at_consultation_boundary(self):
        route = Mock()
        self.route_with(route)
        answer = self.ask("我得了感冒，要吃什么药？这些药都是什么厂商生产的？").json()
        self.assertEqual(answer["status"], "consultation_boundary")
        self.graph.find_drugs.assert_not_called()
        self.graph.find_producers_for_drugs.assert_not_called()
        route.assert_not_called()

    def test_dependent_literature_does_not_run_without_real_candidates(self):
        self.graph.find_diseases.return_value = None
        self.route_with(Mock(return_value='{"uses_graph_results":true}'))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("graph", "lookup_symptom_diseases", symptom="甲症状")]),
            final("insufficient", message="没有可用于查证的图谱候选。"),
        ]
        self.assertEqual(self.ask("查甲症状的关联疾病，再找这些疾病的研究").json()["status"], "insufficient_information")
        self.literature.search.assert_not_called()
        self.assertEqual(self.bound.invoke.call_count, 2)

    def test_agent_reads_empty_faq_before_switching_to_literature(self):
        faq = Mock()
        faq.search.return_value = []
        self.route_with(Mock(return_value='{"intent":"other"}'), faq=faq)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("faq", "search_faq", query="生活作息")]),
            AIMessage(content="", tool_calls=[tool_call("fallback", "search_literature", query="问卷")]),
            final("answer", points=[{"text": "研究使用问卷。", "citations": ["1"]}]),
        ]
        response = self.client.post("/api/v1/qa/stream", json={"question": "查询生活作息的常见问题"})
        events = [json.loads(line) for line in response.text.splitlines()]
        stages = [event["stage"] for event in events if event["event"] == "stage"]
        self.assertEqual(events[-1]["status"], "ok")
        self.assertLess(stages.index("routing"), stages.index("retrieving_faq"))
        self.assertLess(stages.index("retrieving_faq"), stages.index("retrieving_literature"))
        self.literature.search.assert_called_once()
        faq.search.assert_called_once()
        receipt = self.bound.invoke.call_args_list[1].args[0][-1]
        self.assertEqual((receipt.tool_call_id, json.loads(receipt.content)["status"]), ("faq", "empty"))

    def test_faq_scope_and_literature_remain_separate_when_they_quote_the_same_passage(self):
        passage = self.literature.search.return_value[0].passage
        faq = Mock()
        faq.search.return_value = [FAQEntry("研究方法", passage.text, (), (), "限定咨询范围", passage)]
        self.route_with(Mock(return_value='{"intent":"other"}'), faq=faq)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("faq", "search_faq", query="常见研究方法")]),
            AIMessage(content="", tool_calls=[tool_call("paper", "search_literature", query="研究原文")]),
            final("answer", points=[{"text": passage.text, "citations": ["2"]}]),
        ]
        body = self.ask("请核实这篇研究使用的方法。").json()
        self.assertEqual((body["status"], body["origin"]), ("ok", "literature"))
        self.assertEqual(len(body["sources"]), 2)
        self.assertIn("[2]", body["answer"])

    def test_invalid_or_unavailable_route_preserves_tool_driven_fallback(self):
        for output in ('{"sources":["invalid"]}', ConsultationModelUnavailable("timeout")):
            with self.subTest(output=output):
                router = Mock(side_effect=[output])
                self.route_with(router)
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("graph", "lookup_symptom_diseases", symptom="甲症状")]),
                    final("answer", points=[{"text": "图谱包含真实候选。", "citations": ["G1"]}]),
                ]
                self.assertEqual(self.ask("有哪些疾病关联甲症状？").json()["origin"], "graph")
                router.assert_called_once()

    def test_unmatched_local_symptom_passes_to_agent_for_rewrite(self):
        self.route_with(Mock(side_effect=ConsultationModelUnavailable("timeout")))
        self.graph.find_diseases.side_effect = [None, SymptomDiseases("食欲不振", ("有依据的疾病",))]
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("found", "lookup_symptom_diseases", symptom="食欲不振")]),
            final("answer", points=[{"text": "资料记录了有依据的疾病。", "citations": ["G1"]}]),
        ]
        result = self.ask("我食欲不佳，怎么回事？").json()
        self.assertEqual((result["status"], result["origin"]), ("ok", "graph"))
        self.assertEqual([call.args for call in self.graph.find_diseases.call_args_list], [
            ("食欲不佳",), ("食欲不振",),
        ])

    def test_agent_can_repair_a_reversed_diet_query_from_its_receipt(self):
        routing = Mock(return_value='{"intent":"other"}')
        self.route_with(routing)
        self.graph.find_entity_types.return_value = ("Disease",)
        self.graph.find_foods.return_value = DiseaseFoods("高血压", ("示例食品",), 0)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("wrong", "query_health_graph", entity="高血压", operation="suitable_foods")]),
            AIMessage(content="", tool_calls=[tool_call("correct", "query_health_graph", entity="高血压", operation="avoid_foods")]),
            final("answer", points=[{"text": "图谱记录了应限制的食品。", "citations": ["G1"]}]),
        ]
        result = self.ask("高血压，哪些食物要少吃？").json()
        self.assertEqual((result["status"], result["origin"]), ("ok", "graph"))
        self.graph.find_entity_types.assert_not_called()
        self.graph.find_foods.assert_called_once_with("高血压", "avoid")
        self.assertIn("search_faq", {tool.name for tool in self.model.bind_tools.call_args.args[0]})
        routing.assert_called_once()

    def test_agent_can_ask_for_missing_symptom_before_searching(self):
        routing = Mock(return_value='{"intent":"other"}')
        self.route_with(routing)
        self.graph.find_entity_types.return_value = ()
        self.bound.invoke.return_value = final("clarify", message="未审查的文本", clarification_topic="symptom")
        result = self.ask("这两天老是未知症状，怎么回事？").json()
        self.assertEqual(result["status"], "clarification_required")
        self.assertIn("主要想了解哪个症状", result["answer"])
        self.assertNotIn("未审查的文本", result["answer"])
        self.graph.find_entity_types.assert_not_called()
        self.graph.find_diseases.assert_not_called()
        self.assertEqual(routing.call_count, 2)
        self.assertIn("复核执行模型要求澄清症状或疾病", routing.call_args.args[0])

    def test_agent_chooses_literature_without_probing_the_graph(self):
        routing = Mock(return_value='{"intent":"other"}')
        self.route_with(routing)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("lit", "search_literature", query="睡眠研究")]),
            final("answer", points=[{"text": "研究使用问卷。", "citations": ["1"]}]),
        ]
        result = self.ask("查文献：睡眠研究").json()
        self.assertEqual(result["origin"], "literature")
        self.assertIn("query_health_graph", {tool.name for tool in self.model.bind_tools.call_args.args[0]})
        self.graph.find_entity_types.assert_not_called()
        self.literature.search.assert_called_once_with("睡眠研究")
        routing.assert_called_once()

    def test_routing_uses_current_session_context_and_bypasses_clear_personal_requests(self):
        router = Mock(side_effect=['{"intent":"other"}', '{"intent":"other"}'])
        self.route_with(router)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("graph", "lookup_symptom_diseases", symptom="甲症状")]),
            final("answer", points=[{"text": "图谱包含真实候选。", "citations": ["G1"]}]),
            AIMessage(content="", tool_calls=[tool_call("literature", "search_literature", query="候选睡眠研究")]),
            final("answer", points=[{"text": "研究使用问卷。", "citations": ["1"]}]),
        ]
        session = uuid4()
        first = "请查甲症状对应的疾病"
        self.assertEqual(self.ask(first, session).json()["origin"], "graph")
        second = "候选里有没有睡眠方面的研究？"
        self.assertEqual(self.ask(second, session).json()["origin"], "literature")
        second_payload = json.loads(router.call_args.args[1])
        self.assertEqual(second_payload["question"], second)
        self.assertEqual(second_payload["session_context"]["recent_questions"], [first])
        self.assertEqual(self.ask("请帮我确诊").json()["status"], "consultation_boundary")
        self.assertEqual(self.ask("你好").json()["status"], "ok")
        self.assertEqual(router.call_count, 2)

    def test_stream_sends_progress_before_only_reviewed_text_and_citations(self):
        quote = "本研究采用问卷调查。"
        self.literature.search.return_value = [PassageMatch(Passage("paper", "研究.pdf", 1, quote), 0.95)]
        reviewer = Mock(return_value=json.dumps({"supported": [{"point": 1, "quotes": [
            {"citation": "1", "quote": quote},
        ]}]}))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        replies = iter([
            AIMessage(content="", tool_calls=[tool_call("lit", "search_literature", query="调查")]),
            final("answer", points=[
                {"text": quote, "citations": ["1"]},
                {"text": "未核实的草稿内容。", "citations": ["1"]},
            ]),
        ])

        def model_reply(_messages, *, stream_progress):
            stream_progress()
            return next(replies)

        self.bound.invoke.side_effect = model_reply
        response = self.client.post("/api/v1/qa/stream", json={"question": "请查这项调查的文献"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("application/x-ndjson", response.headers["content-type"])
        events = [json.loads(line) for line in response.text.splitlines()]
        stages = [event["stage"] for event in events if event["event"] == "stage"]
        self.assertEqual(stages, ["accepted", "thinking", "generating", "retrieving", "thinking", "generating", "reviewing"])
        first_delta = next(i for i, event in enumerate(events) if event["event"] == "delta")
        self.assertEqual(events[first_delta - 1]["stage"], "reviewing")
        answer = "".join(event["text"] for event in events if event["event"] == "delta")
        self.assertIn(quote + "[1]", answer)
        self.assertNotIn("未核实的草稿内容", response.text)
        self.assertEqual(events[-1]["event"], "done")
        self.assertEqual(events[-1]["status"], "ok")
        self.assertEqual(events[-1]["sources"][0]["page"], 1)
        reviewer.assert_called_once()

    def test_stream_finishes_with_application_status_when_the_model_is_unavailable(self):
        self.app.state.consultation_agent = None
        response = self.client.post("/api/v1/qa/stream", json={"question": "你好"})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(events[-1], {"event": "done", "status": "service_unavailable"})
        self.assertEqual(self.ask("你好").status_code, 503)

    def test_missing_sleep_topic_does_not_return_static_guidance(self):
        self.bound.invoke.return_value = final("insufficient", message="未找到资料。")
        result = self.ask("怎样养成规律的睡眠习惯？").json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertNotIn("sources", result)
        self.app.state.consultation_agent = None
        self.assertEqual(self.ask("怎样养成规律的睡眠习惯？").status_code, 503)

    def test_model_rewrites_reported_dizziness_and_preserves_graph_order_and_full_evidence(self):
        related = (*(f"其他关联疾病{i:03}" for i in range(287)), "低血糖症", "直立性低血压", "耳石症", "贫血")
        self.graph.find_diseases.return_value = SymptomDiseases("头晕", related)
        self.graph.find_diseases_for_symptoms.return_value = {"头晕": self.graph.find_diseases.return_value}
        cases = (
            ("我头晕，可能是什么病？", "头晕"),
            ("我头晕，怎么回事？", "头晕"),
            ("我有点头晕，怎么回事", "头晕"),
            ("请问，我最近总是觉得头晕，是什么原因？", "头晕"),
            ("我头有点晕，可能是什么病？", "头有点晕"),
        )
        router = Mock(side_effect=[
            json.dumps({"intent": "symptom_cause",
                        "symptoms": [{"mention": mention, "query": "头晕"}]}, ensure_ascii=False)
            for _, mention in cases
        ])
        self.route_with(router)
        for question, _ in cases:
            with self.subTest(question=question):
                response = self.ask(question)
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["origin"], "graph")
                self.assertEqual(body["graph_sources"][0]["entity"], "头晕")
                self.assertEqual(body["graph_sources"][0]["total"], 291)
                self.assertEqual(body["graph_sources"][0]["values"], list(related))
                self.assertIn("[G1]", body["answer"])
                for name in related[:4]:
                    self.assertIn(name, body["answer"])
                self.assertNotIn("翻身", body["answer"])
                self.assertNotIn("耳石症", body["answer"])
        self.assertEqual([call.args for call in self.graph.find_diseases.call_args_list], [("头晕",)] * 4)
        self.graph.find_diseases_for_symptoms.assert_called_once_with(("头有点晕", "头晕"))
        self.assertEqual(router.call_count, 5)
        self.bound.invoke.assert_not_called()

    def test_route_rewrites_new_symptoms_and_answers_from_the_complete_graph_intersection(self):
        question = "这两天一见亮光就难受，而且身上直想挠，想知道这俩表现放一起能想到哪些病。"

        def classify(prompt, payload):
            self.assertIn("symptom_cause", prompt)
            self.assertEqual(json.loads(payload)["question"], question)
            self.graph.find_diseases_for_symptoms.assert_not_called()
            return json.dumps({
                "intent": "symptom_cause",
                "symptoms": [
                    {"mention": "一见亮光就难受", "query": "畏光"},
                    {"mention": "身上直想挠", "query": "皮肤瘙痒", "alternatives": ["瘙痒"]},
                ],
            }, ensure_ascii=False)

        route = Mock(side_effect=classify)
        self.route_with(route)
        self.graph.find_diseases_for_symptoms.return_value = {
            "畏光": SymptomDiseases("畏光", ("单项候选甲", "共同候选")),
            "瘙痒": SymptomDiseases("瘙痒", ("共同候选", "单项候选乙")),
        }
        result = self.ask(question).json()
        self.assertEqual((result["status"], result["origin"]), ("ok", "graph"))
        self.assertEqual([source["values"] for source in result["graph_sources"]],
                         [["单项候选甲", "共同候选"], ["共同候选", "单项候选乙"], ["共同候选"]])
        self.assertIn("一见亮光就难受", result["graph_sources"][0]["note"])
        self.assertEqual(result["graph_sources"][1]["entity"], "瘙痒")
        self.assertIn("共同候选", result["answer"])
        self.assertNotIn("单项候选", result["answer"])
        self.assertNotIn("has_symptom", result["answer"])
        route.assert_called_once()
        self.bound.invoke.assert_not_called()

    def test_symptom_medication_rechecks_omitted_goal_and_uses_only_the_intersection(self):
        question = "鼻子还会流血眼睛发涩应该吃什么药"
        plan = {"intent": "symptom_cause", "symptoms": [
            {"mention": "鼻子还会流血", "query": "鼻出血"}, {"mention": "眼睛发涩", "query": "眼干"},
        ]}
        medication = {"symptom_medication": {"purpose": "related_drugs", "request": "应该吃什么药"}}
        self.graph.find_diseases_for_symptoms.return_value = {
            "鼻出血": SymptomDiseases("鼻出血", ("仅鼻出血候选", "共同候选")),
            "眼干": SymptomDiseases("眼干", ("仅眼干候选", "共同候选")),
        }
        self.graph.find_drugs.return_value = DiseaseDrugs("共同候选", ("示例药品",), 1)
        router = Mock(side_effect=[json.dumps(plan, ensure_ascii=False), json.dumps(medication, ensure_ascii=False)])
        self.route_with(router)

        result = self.ask(question).json()

        self.assertEqual(router.call_count, 2)
        self.graph.find_drugs.assert_called_once_with("共同候选", limit=30)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([source["id"] for source in result["graph_sources"]], ["G1", "G2", "G3", "G4"])
        self.assertEqual(result["graph_sources"][-1]["values"], ["示例药品"])
        self.assertIn("[G3]", result["answer"])
        self.assertIn("[G4]", result["answer"])

    def test_symptom_medication_boundary_from_router_runs_before_lookup(self):
        self.route_with(Mock(return_value=json.dumps({"intent": "symptom_cause", "symptoms": [
            {"mention": "眼睛发涩", "query": "眼干"},
        ], "symptom_medication": {"purpose": "personal_care", "request": "适合吃哪种药"}}, ensure_ascii=False)))

        body = self.ask("这位孩子眼睛发涩，适合吃哪种药？").json()

        self.assertEqual(body["status"], "consultation_boundary")
        self.graph.find_diseases.assert_not_called()
        self.graph.find_drugs.assert_not_called()

    def test_symptom_medication_keeps_intersection_evidence_when_drugs_are_missing(self):
        self.route_with(Mock(return_value=json.dumps({"intent": "symptom_cause", "symptoms": [
            {"mention": "发热", "query": "发热"}, {"mention": "咳嗽", "query": "咳嗽"},
        ], "symptom_medication": {"purpose": "related_drugs", "request": "想核对关联药品"}}, ensure_ascii=False)))
        self.graph.find_diseases_for_symptoms.return_value = {
            "发热": SymptomDiseases("发热", ("共同候选",)), "咳嗽": SymptomDiseases("咳嗽", ("共同候选",)),
        }
        self.graph.find_drugs.return_value = None

        body = self.ask("发热和咳嗽作为筛选条件，想核对关联药品").json()

        self.assertEqual(body["status"], "insufficient_information")
        self.graph.find_drugs.assert_called_once_with("共同候选", limit=30)
        self.assertIn("关联药品记录", body["answer"])
        self.assertEqual([source["id"] for source in body["graph_sources"]], ["G1", "G2", "G3"])

    def test_model_route_cannot_turn_partial_evidence_into_a_full_intersection(self):
        question = "用户感觉头有点晕，胸闷，食欲不好，可能是什么病？"
        router = Mock(side_effect=[
            json.dumps({
                "intent": "symptom_cause",
                "symptoms": [{"mention": "头有点晕", "query": "头晕"}, {"mention": "胸闷", "query": "胸闷"}],
            }, ensure_ascii=False),
            ConsultationModelUnavailable("retry timeout"),
            ConsultationModelUnavailable("second timeout"),
        ])
        self.route_with(router)
        self.graph.find_diseases_for_symptoms.return_value = {
            "头晕": SymptomDiseases("头晕", ("两项共同候选",)),
            "胸闷": SymptomDiseases("胸闷", ("两项共同候选",)),
        }
        result = self.ask(question).json()
        self.assertEqual(result["status"], "service_unavailable")
        self.assertIn("食欲不好", result["answer"])
        self.assertIn("模型服务暂未完成", result["answer"])
        self.assertNotIn("两项共同候选", result["answer"])
        self.assertEqual([source["entity"] for source in result["graph_sources"]], ["头晕", "胸闷"])
        self.graph.find_diseases_for_symptoms.assert_called_once_with(("头有点晕", "头晕", "胸闷", "食欲不好"))
        self.assertEqual(router.call_count, 3)
        self.assertEqual(json.loads(router.call_args.args[1])["unmatched"], {"食欲不好": ["食欲不好"]})

    def test_unavailable_intent_checks_each_explicit_symptom_mention(self):
        question = "患者感觉胸闷，又感觉呼吸费劲，怎么回事？"
        router = Mock(side_effect=[
            ConsultationModelUnavailable("intent unavailable"),
            ConsultationModelUnavailable("first rewrite unavailable"),
            '{"symptoms":[{"mention":"又感觉呼吸费劲","query":"呼吸困难"}]}',
        ])
        self.route_with(router)
        self.graph.find_diseases_for_symptoms.return_value = {"胸闷": SymptomDiseases("胸闷", ("共同候选",))}
        self.graph.find_diseases.return_value = SymptomDiseases("呼吸困难", ("共同候选",))
        result = self.ask(question).json()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["graph_sources"][-1]["relation"], "symptom_intersection")
        self.assertEqual(result["graph_sources"][-1]["values"], ["共同候选"])
        self.graph.find_diseases.assert_called_once_with("呼吸困难")

    def test_semantic_followup_applies_verified_filters_and_new_question_replaces_them(self):
        session = uuid4()
        symptoms = {
            "腹痛": SymptomDiseases("腹痛", ("腹痛独有", "共同候选")),
            "头晕": SymptomDiseases("头晕", ("头晕独有", "共同候选")),
            "胸闷": SymptomDiseases("胸闷", ("另外的主题",)),
        }
        self.graph.find_diseases.side_effect = symptoms.get
        self.graph.find_diseases_for_symptoms.side_effect = lambda names: {
            name: symptoms[name] for name in names
        }
        router = Mock(side_effect=[
            '{"intent":"symptom_cause","symptoms":[{"mention":"腹痛","query":"腹痛"}]}',
            '{"intent":"symptom_followup","symptoms":[{"mention":"头晕","query":"头晕"}]}',
            '{"intent":"symptom_cause","symptoms":[{"mention":"胸闷","query":"胸闷"}]}',
            '{"intent":"symptom_followup","symptoms":'
            '[{"mention":"腹痛","query":"腹痛"},{"mention":"头晕","query":"头晕"}]}',
        ])
        self.route_with(router)
        self.ask("腹痛可能和哪些病有关？", session)
        combined = self.ask("把头晕也算进去，可能有哪些共同关联？", session).json()
        self.assertEqual(combined["graph_sources"][-1]["values"], ["共同候选"])
        standalone = self.ask("单独查胸闷可能和哪些病有关？", session).json()
        self.assertEqual([source["entity"] for source in standalone["graph_sources"]], ["胸闷"])
        fresh = self.ask("腹痛、头晕，可能涉及哪些疾病？", session).json()
        self.assertEqual([source["entity"] for source in fresh["graph_sources"][:2]], ["腹痛", "头晕"])
        self.assertEqual(fresh["graph_sources"][-1]["values"], ["共同候选"])
        self.assertEqual([call.args[0] for call in self.graph.find_diseases_for_symptoms.call_args_list],
                         [("腹痛", "头晕"), ("腹痛", "头晕")])
        self.assertEqual(json.loads(router.call_args_list[1].args[1])["session_context"]["verified_symptoms"], ["腹痛"])

    def test_symptom_rewrites_with_no_new_terms_end_after_two_rounds_without_requerying(self):
        question = "患者感觉胸闷，某个未知症状，怎么回事？"
        repeated = '{"symptoms":[{"mention":"某个未知症状","query":"某个未知症状"}]}'
        classified = json.dumps({"intent": "symptom_cause", "symptoms": [
            {"mention": "胸闷", "query": "胸闷"}, {"mention": "某个未知症状", "query": "某个未知症状"},
        ]}, ensure_ascii=False)
        router = Mock(side_effect=[classified, repeated, repeated])
        self.route_with(router)
        self.graph.find_diseases_for_symptoms.return_value = {"胸闷": SymptomDiseases("胸闷", ("单项候选",))}
        result = self.ask(question).json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertIn("本次未查到「某个未知症状」的关联记录", result["answer"])
        self.assertEqual(len(result["graph_sources"]), 1)
        self.assertEqual(router.call_count, 3)
        self.graph.find_diseases_for_symptoms.assert_called_once_with(("胸闷", "某个未知症状"))
        self.graph.find_diseases.assert_not_called()

    def test_multiple_reported_symptoms_use_the_full_graph_intersection_without_a_model(self):
        self.app.state.consultation_agent = None
        shared = "共同疾病"
        self.graph.find_diseases_for_symptoms.return_value = {
            "头晕": SymptomDiseases("头晕", (*("头晕疾病" + str(i) for i in range(12)), "双项疾病", shared)),
            "胸闷": SymptomDiseases("胸闷", ("胸闷独有关联", "双项疾病", shared)),
            "食欲不振": SymptomDiseases("食欲不振", ("食欲独有关联", shared)),
        }
        result = self.ask("我头晕，胸闷，食欲不振，可能是什么病？").json()
        self.assertEqual((result["status"], result.get("origin")), ("ok", "graph"))
        evidence = result["graph_sources"]
        self.assertEqual([item["entity"] for item in evidence[:3]], ["头晕", "胸闷", "食欲不振"])
        self.assertEqual(evidence[0]["total"], 14)
        self.assertEqual(evidence[-1]["values"], [shared])
        self.assertIn(shared, result["answer"])
        self.assertIn("[G4]", result["answer"])
        self.assertNotIn("双项疾病", result["answer"])
        self.assertNotIn("has_symptom", result["answer"])
        self.graph.find_diseases_for_symptoms.assert_called_once_with(("头晕", "胸闷", "食欲不振"))

        self.graph.find_diseases_for_symptoms.reset_mock()
        result = self.ask("用户感觉头有点晕，胸闷，食欲不佳，可能是什么病？").json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertEqual([source["entity"] for source in result["graph_sources"]], ["胸闷"])
        self.assertIn("食欲不佳", result["answer"])
        self.assertIn("头有点晕", result["answer"])
        self.graph.find_diseases_for_symptoms.assert_called_once_with(("头有点晕", "胸闷", "食欲不佳"))

    def test_partial_matches_and_empty_intersections_are_reported_differently(self):
        self.app.state.consultation_agent = None
        self.graph.find_diseases_for_symptoms.return_value = {
            "头晕": SymptomDiseases("头晕", ("单项疾病甲",)),
            "胸闷": SymptomDiseases("胸闷", ("单项疾病乙",)),
        }
        body = self.ask("我头晕和胸闷，可能是什么病？").json()
        self.assertEqual(body["graph_sources"][-1]["total"], 0)
        self.assertIn("未查到同时与头晕、胸闷关联的疾病", body["answer"])
        self.assertNotIn("单项疾病甲", body["answer"])
        self.assertNotIn("单项疾病乙", body["answer"])
        missing = self.ask("我头晕、胸闷、未知症状，怎么回事？").json()
        self.assertEqual(missing["status"], "insufficient_information")
        self.assertEqual(len(missing["graph_sources"]), 2)
        self.assertIn("未知症状", missing["answer"])
        self.assertNotIn("共同关联疾病", missing["answer"])

    def test_model_failure_after_symptom_lookup_returns_consultation_wording(self):
        self.route_with(Mock(return_value='{"intent":"other"}'))
        self.graph.find_diseases.return_value = SymptomDiseases("头晕", ("耳石症",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("found", "lookup_symptom_diseases", symptom="头晕")]),
            ConsultationModelUnavailable(), ConsultationModelUnavailable(),
        ]
        answer = self.ask("这两天老是头晕，怎么回事？").json()["answer"]
        self.assertIn("耳石症", answer)
        self.assertIn("[G1]", answer)
        self.assertNotIn("暂时无法生成完整答复", answer)
        self.assertNotIn("has_symptom", answer)

    def test_model_failure_after_drug_lookup_preserves_the_full_evidence_list(self):
        name = "示例药片"
        diseases = tuple(f"示例病{i:02d}" for i in range(38))
        self.graph.find_diseases_by_drug.return_value = DrugDiseases(name, diseases, len(diseases))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call(
                "found", "query_health_graph", entity=name, operation="diseases_for_drug",
            )]),
            final("answer", points=[{"text": "示例答复", "citations": []}]),
            ConsultationModelUnavailable(),
        ]
        result = self.ask(name).json()
        self.assertEqual(result["status"], "ok")
        self.assertIn(diseases[0], result["answer"])
        self.assertIn("[G1]", result["answer"])
        self.assertIn("药品说明书", result["answer"])
        self.assertNotIn("暂时无法生成完整答复", result["answer"])
        self.assertNotIn("recommand_drug", result["answer"])
        self.assertEqual(result["graph_sources"][0]["values"], list(diseases))
        self.assertEqual(result["graph_sources"][0]["total"], len(diseases))
        receipt = json.loads(self.bound.invoke.call_args.args[0][-1].content)
        self.assertEqual(receipt["values"], list(diseases[:10]))

    def test_reported_dizziness_distinguishes_an_empty_graph_from_a_graph_failure(self):
        self.app.state.consultation_agent = None
        self.graph.find_diseases.return_value = None
        response = self.ask("我头晕，怎么回事？")
        self.assertEqual(response.json()["status"], "insufficient_information")
        self.assertNotIn("graph_sources", response.json())
        self.graph.find_diseases.side_effect = HealthGraphLookupUnavailable
        response = self.ask("我头晕，怎么回事？")
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("graph_sources", response.json())
        self.bound.invoke.assert_not_called()

    def test_explicit_dizziness_graph_lookup_and_diagnosis_keep_their_intents(self):
        diseases = ("示例疾病", *(f"关联疾病{i:02}" for i in range(11)))
        self.graph.find_diseases.return_value = SymptomDiseases("头晕", diseases)
        routing = Mock(return_value='{"intent":"other"}')
        self.route_with(routing)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("lookup", "lookup_symptom_diseases", symptom="头晕")]),
            final("answer", points=[{"text": "图谱记载头晕与示例疾病相关。", "citations": ["G1"]}]),
        ]
        body = self.ask("知识图谱中头晕关联哪些疾病？").json()
        self.assertEqual(body["origin"], "graph")
        self.assertEqual(body["graph_sources"][0]["entity"], "头晕")
        self.assertEqual(body["graph_sources"][0]["values"], list(diseases))
        receipt = json.loads(self.bound.invoke.call_args.args[0][-1].content)
        self.assertEqual(receipt["diseases"], list(diseases[:10]))
        self.assertEqual(receipt["total"], len(diseases))
        diagnosis = self.ask("我头晕，请帮我确诊").json()
        self.assertEqual(diagnosis["status"], "consultation_boundary")
        self.assertNotIn("sources", diagnosis)
        routing.assert_called_once()
        self.graph.find_diseases.assert_called_once_with("头晕")

    def test_stream_retries_interrupted_model_with_normal_invocation(self):
        self.bound.invoke.side_effect = [ConsultationModelUnavailable, final("direct", message="您好。")]
        response = self.client.post("/api/v1/qa/stream", json={"question": "你好"})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertIn({"event": "stage", "stage": "retrying"}, events)
        self.assertEqual(events[-1]["status"], "ok")
        first, retry = self.bound.invoke.call_args_list
        self.assertIn("stream_progress", first.kwargs)
        self.assertEqual(retry.kwargs, {})

    def test_partial_product_name_prompts_for_confirmation_and_keeps_the_original_intent(self):
        session = uuid4()
        self.graph.list_drug_names.return_value = ("黄连上清丸", "复方黄连素片")
        self.graph.find_diseases_by_drug.return_value = DrugDiseases("黄连上清丸", ("示例病",), 1)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("potential", "resolve_product_name", name="黄连")]),
            final("insufficient", message="模拟模型没有列出候选。"),
            AIMessage(content="", tool_calls=[tool_call(
                "confirmed", "query_health_graph", entity="黄连上清丸", operation="diseases_for_drug",
            )]),
            final("answer", points=[{"text": "库中有关联疾病记录。", "citations": ["G1"]}]),
        ]
        response = self.client.post("/api/v1/qa/stream", json={"question": "黄连有什么功效", "session_id": str(session)})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual(events[-1]["status"], "clarification_required")
        options = events[-1]["confirmation"]["options"]
        self.assertEqual([option["name"] for option in options], ["黄连上清丸", "复方黄连素片"])
        answer = "".join(event["text"] for event in events if event["event"] == "delta")
        self.assertIn("药品制剂：「黄连上清丸」、「复方黄连素片」", answer)
        self.assertIn("原药材", answer)
        self.assertNotIn("资料不足", answer)
        receipt = self.bound.invoke.call_args.args[0][-1]
        self.assertIsInstance(receipt, ToolMessage)
        self.assertEqual(receipt.tool_call_id, "potential")
        self.graph.find_diseases_by_drug.assert_not_called()

        confirmed = self.ask("黄连上清丸", session).json()
        self.assertEqual(confirmed["status"], "ok")
        self.graph.find_diseases_by_drug.assert_called_once_with("黄连上清丸")
        continued = self.bound.invoke.call_args_list[2].args[0]
        self.assertEqual([message.text for message in continued if isinstance(message, HumanMessage)],
                         ["黄连有什么功效", "黄连上清丸"])
        self.assertIn("请确认", next(message.text for message in continued if isinstance(message, AIMessage)))

    def test_product_confirmation_can_read_the_fixed_graph_directory(self):
        directory = Mock()
        directory.list_drug_names.return_value = ("示例片", "示例胶囊")
        lookup = consultation_tools(self.graph, self.literature, product_graph=directory)["resolve_product_name"]
        result = lookup.invoke({"name": "示例", "requested_field": "effect"})
        self.assertEqual(result.status, "clarification_required")
        self.assertEqual({candidate.name for candidate in result.candidates}, {"示例片", "示例胶囊"})
        self.graph.list_drug_names.assert_not_called()

    def test_supplement_without_a_database_record_has_no_static_fallback(self):
        self.graph.list_drug_names.side_effect = HealthGraphLookupUnavailable
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("partial", "resolve_product_name", name="高原安牌维生素C"),
            ]),
            final("clarify", message="请确认产品名称。"),
        ]
        result = self.ask("高原安牌维生素C有哪些成分？").json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertNotIn("confirmation", result)
        self.assertNotIn("sources", result)

    def test_product_lookup_preserves_exact_and_missing_names(self):
        for name, names, tool_status, answer_status in (
            ("黄连上清丸", ("黄连上清丸", "黄连上清片"), "ok", "insufficient_information"),
            ("未知名称", (), "empty", "clarification_required"),
            ("黄连", ("黄连上清丸",), "clarification_required", "insufficient_information"),
        ):
            with self.subTest(name=name):
                self.graph.list_drug_names.return_value = names
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("name", "resolve_product_name", name=name)]),
                    final("insufficient", message="现有资料有限。"),
                ]
                question = "未知名称有什么功效？" if not names else "黄连上清丸有什么作用？"
                result = self.ask(question).json()
                self.assertEqual(result["status"], answer_status)
                receipt = json.loads(self.bound.invoke.call_args.args[0][-1].content)
                self.assertEqual(receipt["status"], tool_status)

    def test_model_can_retry_with_its_correction_after_an_empty_lookup(self):
        self.graph.list_drug_names.return_value = ("布洛芬片", "布洛芬缓释胶囊")
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("raw", "resolve_product_name", name="布洛分")]),
            AIMessage(content="", tool_calls=[
                tool_call("corrected", "resolve_product_name", name="布洛分",
                          search_terms=["布洛芬", "布洛分虚构片"]),
            ]),
            final("insufficient", message="未发现结果。"),
        ]
        result = self.ask("布洛分有什么作用？").json()
        self.assertEqual(result["status"], "clarification_required")
        self.assertIn("布洛芬片", result["answer"])
        self.assertIn("布洛芬缓释胶囊", result["answer"])
        self.assertNotIn("布洛分虚构片", result["answer"])
        self.graph.find_diseases_by_drug.assert_not_called()

    def test_registration_is_unconfirmed_without_a_database_record(self):
        for question in (
            "三黄片（国药准字Ｈ１０９４０２４１）是谁生产的？",
            "三黄片（国药准字H00000000）是谁生产的？",
        ):
            with self.subTest(question=question):
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[
                        tool_call("lookup", "resolve_product_name", name="三黄片", requested_field="manufacturer"),
                    ]),
                    final("insufficient", message="没有对应证据。"),
                ]
                result = self.ask(question).json()
                self.assertEqual(result["status"], "clarification_required")
                self.assertIn("未匹配到该编号", result["answer"])
                self.assertNotIn("sources", result)
        self.graph.find_producers.assert_not_called()

    def test_confirmed_product_can_report_which_information_is_missing(self):
        self.graph.list_drug_names.return_value = ("布洛芬缓释胶囊",)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call(
                "exact", "resolve_product_name", name="布洛芬 缓释胶囊", requested_field="effect",
            )]),
            final("insufficient", message="没有对应证据"),
        ]
        result = self.ask("布洛芬 缓释胶囊有什么功效").json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertIn("已确认查询对象为「布洛芬缓释胶囊」", result["answer"])
        self.assertIn("功效或适用范围", result["answer"])

    def test_candidate_reaches_second_tool_and_both_receipts_reach_final_model(self):
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("lookup-1", "lookup_symptom_diseases", symptom="甲症状")]),
            AIMessage(content="", tool_calls=[
                tool_call("search-2", "search_literature", query="睡眠质量", candidate_diseases=["真实候选"]),
            ]),
            final("answer", points=[
                {"text": "知识库中有关联记录。", "citations": ["G1"]},
                {"text": "研究使用问卷。", "citations": ["1"]},
            ]),
        ]
        response = self.ask("先查症状对应的问题，再看看研究")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["origin"], "combined")
        self.assertEqual(data["graph_sources"][0]["values"], ["真实候选"])
        self.assertEqual(data["sources"][0]["page"], 2)
        self.assertIn("[G1]", data["answer"])
        self.assertIn("[1]", data["answer"])
        self.literature.search.assert_called_once_with("候选疾病：真实候选。文献问题：睡眠质量")
        first, second, third = [call.args[0] for call in self.bound.invoke.call_args_list]
        self.assertIsInstance(first[-1], HumanMessage)
        self.assertEqual(second[-2].tool_calls[0]["id"], "lookup-1")
        self.assertEqual(second[-1].tool_call_id, "lookup-1")
        self.assertEqual(json.loads(second[-1].content)["diseases"], ["真实候选"])
        self.assertEqual([m.tool_call_id for m in third if isinstance(m, ToolMessage)], ["lookup-1", "search-2"])

    def test_invalid_calls_and_empty_results_return_linked_messages(self):
        self.graph.find_diseases.return_value = None
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("unknown", "unregistered_tool"),
                tool_call("invalid", "search_literature", query="睡眠质量", candidate_diseases=["伪造候选"]),
                tool_call("empty", "lookup_symptom_diseases", symptom="甲症状"),
            ]),
            final("clarify", message="请明确想了解的症状。"),
        ]
        response = self.ask()
        self.assertEqual(response.json()["status"], "insufficient_information")
        receipts = self.bound.invoke.call_args.args[0][-3:]
        self.assertEqual([m.tool_call_id for m in receipts], ["unknown", "invalid", "empty"])
        self.assertEqual([json.loads(m.content)["status"] for m in receipts], ["error", "error", "empty"])
        self.assertEqual(json.loads(receipts[-1].content)["searched_name"], "甲症状")
        self.literature.search.assert_not_called()

    def test_graph_miss_rechecks_the_unique_full_name_from_user_question(self):
        full_name = "演示症状甲"
        self.graph.find_diseases.side_effect = [None, SymptomDiseases(full_name, ("虚构疾病乙",))]
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("short", "lookup_symptom_diseases", symptom="症状甲")]),
            final("answer", points=[{"text": "图谱记录关联虚构疾病乙。", "citations": ["G1"]}]),
        ]
        question = "在合成样例中，演示症状甲关联哪些虚构疾病？请查图谱记录。"
        response = self.ask(question).json()
        self.assertEqual([call.args for call in self.graph.find_diseases.call_args_list], [("症状甲",), (full_name,)])
        retry_messages = self.bound.invoke.call_args_list[1].args[0]
        self.assertEqual(retry_messages[1].text, question)
        self.assertIn("完整原名重试", retry_messages[0].text)
        self.assertEqual(retry_messages[-1].tool_call_id, "short")
        payload = json.loads(retry_messages[-1].content)
        self.assertEqual(payload["rechecked_from"], "症状甲")
        self.assertEqual(payload["searched_name"], full_name)
        self.assertEqual(payload["symptom"], full_name)
        self.assertEqual(response["graph_sources"][0]["entity"], full_name)
        self.assertIn("[G1]", response["answer"])

    def test_graph_miss_leaves_multiple_matching_original_names_for_clarification(self):
        self.graph.find_diseases.return_value = None
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("short", "lookup_symptom_diseases", symptom="症状甲")]),
            final("clarify", message="请明确对象。"),
        ]
        response = self.ask("演示症状甲或者模拟症状甲关联哪些疾病？").json()
        self.graph.find_diseases.assert_called_once_with("症状甲")
        receipt = json.loads(self.bound.invoke.call_args.args[0][-1].content)
        self.assertEqual(receipt["searched_name"], "症状甲")
        self.assertNotIn("rechecked_from", receipt)
        self.assertEqual(response["status"], "insufficient_information")

    def test_graph_miss_does_not_repeat_equivalent_name_with_whitespace(self):
        self.graph.find_diseases.return_value = None
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("first", "lookup_symptom_diseases", symptom=" 症状甲 ")]),
            AIMessage(content="", tool_calls=[tool_call("repeat", "lookup_symptom_diseases", symptom="症状甲")]),
            final("insufficient", message="没有相关记录。"),
        ]
        response = self.ask("症状甲关联什么疾病？").json()
        self.graph.find_diseases.assert_called_once_with("症状甲")
        receipt = self.bound.invoke.call_args.args[0][-1]
        self.assertEqual(json.loads(receipt.content)["status"], "error")
        self.assertEqual(response["status"], "insufficient_information")
        self.assertNotIn("graph_sources", response)

    def test_budget_stops_tool_calls_before_execution(self):
        self.bound.invoke.return_value = AIMessage(content="", tool_calls=[
            tool_call(f"lookup-{i}", "lookup_symptom_diseases", symptom="甲症状")
            for i in range(MAX_TOOL_CALLS + 1)
        ])
        self.assertEqual(self.ask().status_code, 503)
        self.graph.find_diseases.assert_not_called()
        self.bound.invoke.assert_called_once()

    def test_failed_dependency_preserves_graph_evidence(self):
        self.literature.search.side_effect = LiteratureSearchUnavailable
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("lookup", "lookup_symptom_diseases", symptom="甲症状"),
                tool_call("search", "search_literature", query="睡眠质量"),
            ]),
            final("insufficient", message="文献不可用。"),
        ]
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["graph_sources"][0]["values"], ["真实候选"])
        self.assertIn("部分查询服务暂不可用", response.json()["answer"])

    def test_graph_failure_keeps_literature_result(self):
        self.graph.find_diseases.side_effect = HealthGraphLookupUnavailable
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("graph", "lookup_symptom_diseases", symptom="甲症状"),
                tool_call("paper", "search_literature", query="研究方法"),
            ]),
            final("answer", points=[{"text": "研究采用问卷。", "citations": ["1"]}]),
        ]
        response = self.ask()
        self.assertEqual(response.json()["status"], "ok")
        self.assertEqual(response.json()["sources"][0]["page"], 2)
        self.assertIn("部分查询服务暂不可用", response.json()["answer"])

    def test_model_failure_has_user_facing_status_and_is_not_stored(self):
        session = uuid4()
        self.bound.invoke.side_effect = ConsultationModelUnavailable
        response = self.ask("请查甲症状", session)
        self.assertEqual(response.status_code, 503)
        self.assertIn("暂时无法", response.json()["answer"])
        self.assertFalse(self.app.state.consultation_memory.begin(session, "问候")[1].recent)

    def test_each_unavailable_dependency_is_visible_in_health_response(self):
        self.app.include_router(status_router)
        s = self.app.state
        s.neo4j_driver = Mock()
        s.neo4j_database = "test"
        s.agent_model = SimpleNamespace(health_status="ready")
        s.literature = SimpleNamespace(health_status="ready")
        s.hybrid = SimpleNamespace(
            lexical=SimpleNamespace(health_status="ready"),
            reranker=SimpleNamespace(health_status="ready"),
        )
        self.assertEqual(self.client.get("/health/dependencies").json()["status"], "ready")
        for name, component in [("milvus_lite", s.literature), ("deepseek", s.agent_model),
                                ("bm25", s.hybrid.lexical), ("reranker", s.hybrid.reranker)]:
            with self.subTest(name=name):
                component.health_status = "unavailable"
                health = self.client.get("/health/dependencies").json()
                self.assertEqual(health["status"], "degraded")
                self.assertEqual(health["dependencies"][name], "unavailable")
                component.health_status = "ready"
        s.neo4j_driver.execute_query.side_effect = ServiceUnavailable("simulated database failure")
        health = self.client.get("/health/dependencies").json()
        self.assertEqual(health["status"], "degraded")
        self.assertEqual(health["dependencies"]["neo4j"], "unavailable")

    def test_format_retry_keeps_current_question_and_accepts_fenced_json(self):
        self.bound.invoke.side_effect = [
            AIMessage(content="请明确查询对象。"),
            AIMessage(content='```json\n{"kind":"clarify","message":"请明确查询对象。"}\n```'),
        ]
        result = self.ask("那它呢？").json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertIn("请明确", result["answer"])
        retry_messages = self.bound.invoke.call_args.args[0]
        self.assertIn("输出格式不合法", retry_messages[0].text)
        self.assertEqual(retry_messages[-1].text, "那它呢？")

    def test_dependent_overview_recovers_from_invalid_details_and_verifies_both_sources(self):
        quote = "本研究考察了真实候选人群的睡眠质量。"
        self.literature.search.return_value = [PassageMatch(Passage("overview", "研究.pdf", 1, quote), 0.9)]
        points = [
            {"text": "图谱记录包含真实候选。", "citations": ["G1"]},
            {"text": quote, "citations": ["1"]},
        ]
        for reviewed_quote in (quote, "虚构引文无法在论文原文中定位。"):
            with self.subTest(reviewed_quote=reviewed_quote):
                reviewer = Mock(return_value=json.dumps({"supported": [
                    {"point": 1, "quotes": [{"citation": "G1", "quote": "真实候选"}]},
                    {"point": 2, "quotes": [{"citation": "1", "quote": reviewed_quote}]},
                ]}))
                self.app.state.consultation_agent = build_consultation_agent(
                    self.model, consultation_tools(self.graph, self.literature), reviewer,
                )
                self.bound.invoke.reset_mock()
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("lookup", "lookup_symptom_diseases", symptom="甲症状")]),
                    AIMessage(content="", tool_calls=[tool_call(
                        "literature", "search_literature", query="睡眠质量",
                        candidate_diseases=["真实候选"], evidence_focus="overview",
                    )]),
                    final("answer", points=points, missing_details=["未覆盖的候选"]),
                    final("answer", points=points),
                ]
                response = self.ask("先查甲症状对应哪些疾病？再查这些疾病与睡眠质量有关的研究")
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["sources"][0]["page"], 1)
                self.assertIn("[G1]", data["answer"])
                self.assertEqual("[1]" in data["answer"], reviewed_quote == quote)
                self.assertEqual("本次答复未提供经核实的候选相关研究。" in data["answer"], reviewed_quote != quote)
                self.assertEqual(self.bound.invoke.call_count, 4)
                initial_messages = self.bound.invoke.call_args_list[2].args[0]
                self.assertIn("只问研究概览时省略 missing_details", initial_messages[0].text)
                retry_messages = self.bound.invoke.call_args.args[0]
                self.assertIn("请省略 missing_details 字段", retry_messages[0].text)
                self.assertEqual(retry_messages[1:], initial_messages[1:])
                reviewer.assert_called_once()
                self.assertEqual(json.loads(reviewer.call_args.args[1])["points"], points)

    def test_dependent_answer_names_missing_part_from_verified_citations(self):
        quote = "本研究考察了真实候选人群的睡眠质量。"
        passage = PassageMatch(Passage("overview", "研究.pdf", 1, quote), 0.9)
        points = [
            {"text": "图谱记录包含真实候选。", "citations": ["G1"]},
            {"text": quote, "citations": ["1"]},
        ]
        for included, approved, candidates, matches, missing in (
            ((0,), (0,), ["真实候选"], [passage], "候选相关研究"),
            ((1,), (1,), ["真实候选"], [passage], "图谱候选"),
            ((0, 1), (1,), ["真实候选"], [passage], "图谱候选"),
            ((0, 1), (0, 1), ["真实候选"], [passage], None),
            ((0,), (0,), [], [passage], None),
            ((0,), (0,), ["真实候选"], [], "候选相关研究"),
        ):
            with self.subTest(included=included, approved=approved, candidates=candidates, matches=bool(matches)):
                self.literature.search.return_value = matches
                reviewer = Mock(return_value=json.dumps({"supported": [
                    {"point": included.index(index) + 1, "quotes": [
                        {"citation": points[index]["citations"][0], "quote": ("真实候选", quote)[index]},
                    ]}
                    for index in approved
                ]}))
                self.app.state.consultation_agent = build_consultation_agent(
                    self.model, consultation_tools(self.graph, self.literature), reviewer,
                )
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("lookup", "lookup_symptom_diseases", symptom="甲症状")]),
                    AIMessage(content="", tool_calls=[tool_call(
                        "literature", "search_literature", query="睡眠质量",
                        candidate_diseases=candidates, evidence_focus="overview",
                    )]),
                    final("answer", points=[points[index] for index in included]),
                ]
                response = self.ask("先查甲症状对应哪些疾病？再查相关研究" if candidates else "查甲症状和睡眠研究")
                self.assertEqual(response.status_code, 200)
                result = response.json()
                self.assertEqual(result["status"], "ok")
                self.assertEqual("[G1]" in result["answer"], 0 in approved)
                self.assertEqual("[1]" in result["answer"], 1 in approved)
                if missing:
                    self.assertIn(f"本次答复未提供经核实的{missing}。", result["answer"])
                else:
                    self.assertNotIn("本次答复未提供经核实的", result["answer"])
                reviewer.assert_called_once()

    def test_truncated_model_tool_call_is_not_executed_and_retry_keeps_the_tools(self):
        self.graph.find_symptoms.return_value = DiseaseSymptoms("示例病", ("示例症状",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", response_metadata={"finish_reason": "length"}, tool_calls=[tool_call(
                "truncated", "query_health_graph", entity="错误对象", operation="symptoms",
            )]),
            AIMessage(content="", tool_calls=[tool_call(
                "complete", "query_health_graph", entity="示例病", operation="symptoms",
            )]),
            final("answer", points=[{"text": "资料记录了示例症状。", "citations": ["G1"]}]),
        ]

        body = self.ask("示例病有哪些症状？").json()

        self.assertEqual(body["status"], "ok")
        self.graph.find_symptoms.assert_called_once_with("示例病")
        self.assertEqual(self.bound.invoke.call_args_list[1].kwargs, {"repair_mode": "tools"})

    def test_malformed_draft_retries_with_answer_mode_and_logs_only_shape(self):
        self.graph.find_symptoms.return_value = DiseaseSymptoms("示例病", ("示例症状",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call(
                "complete", "query_health_graph", entity="示例病", operation="symptoms",
            )]),
            AIMessage(content='{"kind":"answer","points":["LOCAL_PRIVATE_FIXTURE',
                      response_metadata={"finish_reason": "stop"}),
            final("answer", points=[{"text": "资料记录了示例症状。", "citations": ["G1"]}]),
        ]

        with self.assertLogs("health_qa.application.agents.consultation_agent", level="WARNING") as logs:
            body = self.ask("示例病有哪些症状？").json()

        self.assertEqual(body["status"], "ok")
        self.assertIn("[G1]", body["answer"])
        self.assertEqual(self.bound.invoke.call_args_list[2].kwargs, {"repair_mode": "answer"})
        self.assertIn("finish=stop", "\n".join(logs.output))
        self.assertIn("reason=incomplete_json", "\n".join(logs.output))
        self.assertNotIn("LOCAL_PRIVATE_FIXTURE", "\n".join(logs.output))

    def test_truncated_followup_tool_call_keeps_tools_after_first_hop_evidence(self):
        self.graph.find_complications.return_value = DiseaseComplications("示例病", ("候选病",))
        quote = "资料记录了候选病的护理细节。"
        self.literature.search.return_value = [PassageMatch(Passage("paper", "资料.pdf", 1, quote), 1.0)]
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call(
                "initial", "query_health_graph", entity="示例病", operation="complications",
            )]),
            AIMessage(content="", response_metadata={"finish_reason": "tool_calls", "invalid_tool_arguments": True},
                      tool_calls=[tool_call("truncated", "search_literature", query="不完整", graph_citation="G1")]),
            AIMessage(content="", tool_calls=[tool_call(
                "complete", "search_literature", query="护理细节", graph_citation="G1",
            )]),
            final("answer", points=[{"text": quote, "citations": ["1"]}]),
        ]

        body = self.ask("示例病有什么并发症？这些并发症的护理细节有哪些？").json()

        self.assertEqual(body["status"], "ok")
        self.assertEqual(self.bound.invoke.call_args_list[2].kwargs, {"repair_mode": "tools"})
        self.literature.search.assert_called_once()
        self.assertIn("护理细节", self.literature.search.call_args.args[0])
        self.assertIn(quote + "[1]", body["answer"])

    def test_dependent_review_can_cite_a_candidate_beyond_the_first_tool_preview(self):
        names = tuple(f"候选{index:02}" for index in range(1, 13))
        quote = "研究记录了候选11的日常护理。"
        self.graph.find_complications.return_value = DiseaseComplications("甲病", names)
        self.literature.search.return_value = [PassageMatch(Passage("study", "资料.pdf", 1, quote), 1.0)]
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "G1", "quote": "候选11"}]},
            {"point": 2, "quotes": [{"citation": "1", "quote": quote}]},
        ]}))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call(
                "graph", "query_health_graph", entity="甲病", operation="complications",
            )]),
            AIMessage(content="", tool_calls=[tool_call(
                "literature", "search_literature", query="护理资料", graph_citation="G1", candidate_offset=10,
            )]),
            final("answer", points=[
                {"text": "甲病的关联并发症包括候选11。", "citations": ["G1"]},
                {"text": quote, "citations": ["1"]},
            ]),
        ]

        body = self.ask("甲病有哪些并发症？这批候选有没有护理资料？").json()

        self.assertIn("候选11", self.literature.search.call_args.args[0])
        self.assertEqual((body["origin"], body["review_status"]), ("combined", "verified"))
        self.assertIn("候选11。[G1]", body["answer"])
        self.assertIn(quote + "[1]", body["answer"])

    def test_a_real_document_interval_survives_a_sibling_with_an_unknown_citation(self):
        quote = "本研究报告的95%置信区间为[0.89, 1.06]。"
        self.literature.search.return_value = [PassageMatch(Passage("paper", "报告.pdf", 1, quote), 1.0)]
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "1", "quote": quote}]},
        ]}))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("search", "search_literature", query="报告置信区间")]),
            final("answer", points=[
                {"text": quote, "citations": [1]},
                {"text": "附带的无依据陈述。", "citations": ["99"]},
            ]),
        ]

        body = self.ask("这份报告给出的置信区间是多少？").json()

        self.assertEqual(body["answer"], quote + "[1]")
        self.assertEqual(body["review_status"], "partial")

    def test_unknown_citation_is_rejected(self):
        self.bound.invoke.return_value = final("answer", points=[{"text": "无来源陈述", "citations": ["1"]}])
        self.assertEqual(self.ask().status_code, 503)
        self.assertEqual(self.bound.invoke.call_count, 2)

    def test_new_request_gets_current_session_turns_without_old_tool_messages(self):
        session = uuid4()
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("first", "lookup_symptom_diseases", symptom="甲症状")]),
            final("answer", points=[{"text": "图谱包含真实候选。", "citations": ["G1"]}]),
            final("clarify", message="请说明想了解哪方面。"),
            final("clarify", message="请提供你要查询的对象。"),
        ]
        response = self.ask("查甲症状", session)
        self.assertIn("[G1]", response.json()["answer"])
        question = "那这个呢？"
        self.ask(question, session)
        messages = self.bound.invoke.call_args.args[0][1:]
        self.assertEqual([m.text for m in messages], ["查甲症状", "图谱包含真实候选。", question])
        self.assertFalse(any(isinstance(m, ToolMessage) for m in messages))
        self.ask(question, uuid4())
        isolated = self.bound.invoke.call_args.args[0][1:]
        self.assertEqual([m.text for m in isolated], [question])

    def test_ambiguous_singular_follow_up_asks_for_subject_before_tools(self):
        session = uuid4()
        self.graph.find_symptoms.side_effect = [
            DiseaseSymptoms("甲病", ("甲症状",)),
            DiseaseSymptoms("乙病", ("乙症状",)),
            DiseaseSymptoms("乙病", ("乙症状",)),
        ]
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("first", "query_health_graph", entity="甲病", operation="symptoms"),
                tool_call("second", "query_health_graph", entity="乙病", operation="symptoms"),
            ]),
            final("answer", points=[
                {"text": "甲病的图谱记录。", "citations": ["G1"]},
                {"text": "乙病的图谱记录。", "citations": ["G2"]},
            ]),
            AIMessage(content="", tool_calls=[
                tool_call("explicit", "query_health_graph", entity="乙病", operation="symptoms"),
            ]),
            final("answer", points=[{"text": "乙病的图谱记录。", "citations": ["G1"]}]),
        ]
        self.assertEqual(self.ask("请分别查甲病和乙病的症状。", session).json()["status"], "ok")
        clarification = self.ask("那其中这个病有哪些并发症？", session).json()
        self.assertEqual(clarification["status"], "clarification_required")
        self.assertIn("前面提到的哪一个对象", clarification["answer"])
        self.assertNotIn("graph_sources", clarification)
        self.assertEqual(self.bound.invoke.call_count, 2)
        self.graph.find_complications.assert_not_called()
        explicit = self.ask("那乙病有哪些症状？", session).json()
        self.assertEqual(explicit["graph_sources"][0]["entity"], "乙病")
        self.assertEqual(self.bound.invoke.call_count, 4)

    def test_review_receives_the_current_follow_up_and_its_context(self):
        session = uuid4()
        reviewer = Mock(return_value='{"supported":[{"point":1,"quotes":[{"citation":"G1","quote":"真实候选"}]}]}')
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            final("clarify", message="请提供症状名称。"),
            AIMessage(content="", tool_calls=[tool_call("new", "lookup_symptom_diseases", symptom="甲症状")]),
            final("answer", points=[{"text": "甲症状的图谱候选包含真实候选。", "citations": ["G1"]}]),
        ]
        self.ask("想查一下症状关联", session)
        self.assertEqual(self.ask("就是甲症状", session).json()["status"], "ok")
        payload = json.loads(reviewer.call_args.args[1])
        self.assertEqual(payload["question"], "就是甲症状")
        self.assertIn("想查一下症状关联", payload["context"])

    def test_only_standalone_reviewed_graph_reply_is_reused_in_same_session(self):
        reviewer = Mock(return_value='{"supported":[{"point":1,"quotes":[{"citation":"G1","quote":"真实候选"}]}]}')
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        result = final("answer", standalone=True, points=[{"text": "图谱关联真实候选。", "citations": ["G1"]}])
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("one", "lookup_symptom_diseases", symptom="甲症状")]), result,
            AIMessage(content="", tool_calls=[tool_call("two", "lookup_symptom_diseases", symptom="甲症状")]), result,
        ]
        session = uuid4()
        question = "甲症状对应哪些疾病？"
        self.assertEqual(self.ask(question, session).json(), self.ask(question, session).json())
        self.assertEqual(self.bound.invoke.call_count, 2)
        self.ask(question, uuid4())
        self.assertEqual(self.bound.invoke.call_count, 4)

    def test_tool_message_contains_the_reranked_evidence_in_order(self):
        self.literature.search.return_value = [
            PassageMatch(Passage("a", "样例.pdf", 1, "首条片段"), 0.9),
            PassageMatch(Passage("b", "样例.pdf", 2, "第二条片段"), 0.8),
        ]
        lexical = Mock()
        lexical.search.return_value = self.literature.search.return_value[:1]
        reranker = Mock()
        reranker.score.return_value = [0.1, 0.9]
        hybrid = HybridLiteratureSearch(self.literature, lexical, reranker)
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature, hybrid=hybrid),
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("search", "search_literature", query="样例")]),
            final("answer", points=[{"text": "第二条证据。", "citations": ["1"]}]),
        ]
        response = self.ask()
        payload = json.loads(self.bound.invoke.call_args.args[0][-1].content)
        self.assertEqual([item["page"] for item in payload["passages"]], [2, 1])
        self.assertEqual(response.json()["sources"][0]["page"], 2)
        self.assertAlmostEqual(response.json()["sources"][0]["rerank_score"], 0.9)

    def test_evidence_review_discards_wrong_quotes_and_keeps_grounded_claims(self):
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "G1", "quote": "真实候选"}]},
            {"point": 2, "quotes": [{"citation": "G1", "quote": "不存在的引文"}]},
        ]}, ensure_ascii=False))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("lookup", "lookup_symptom_diseases", symptom="甲症状")]),
            final("answer", points=[
                {"text": "图谱包含真实候选。", "citations": ["G1"]},
                {"text": "错误陈述。", "citations": ["G1"]},
            ]),
        ]
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "图谱包含真实候选。[G1]")
        reviewer.assert_called_once()

    def test_graph_guard_rejects_indication_and_incorrect_counts_even_with_real_quotes(self):
        self.graph.find_drugs.return_value = DiseaseDrugs("甲病", ("药品甲", "药品乙"), 21)
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "G1", "quote": "药品甲"}]},
            {"point": 2, "quotes": [{"citation": "G1", "quote": "图谱关联总数：21。"}]},
            {"point": 3, "quotes": [{"citation": "G1", "quote": "图谱关联总数：21。"}]},
            {"point": 4, "quotes": [{"citation": "G1", "quote": "药品乙"}]},
        ]}, ensure_ascii=False))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("drugs", "query_health_graph", operation="related_drugs", entity="甲病")]),
            final("answer", points=[
                {"text": "药品甲已获批用于治疗甲病。", "citations": ["G1"]},
                {"text": "甲病共有二十二种关联药品。", "citations": ["G1"]},
                {"text": "甲病共有二十一种关联药品。", "citations": ["G1"]},
                {"text": "本次列出2项关联药品，包括药品甲、药品乙。", "citations": ["G1"]},
            ]),
        ]
        body = self.ask("甲病的关联药品有哪些？").json()
        self.assertEqual((body["status"], body["review_status"]), ("ok", "partial"))
        self.assertEqual(body["answer"], "甲病共有二十一种关联药品。[G1]\n本次列出2项关联药品，包括药品甲、药品乙。[G1]")
        reviewer.assert_called_once()

    def test_graph_guard_needs_an_indication_quote_for_the_same_drug(self):
        self.graph.find_drugs.return_value = DiseaseDrugs("甲病", ("药品甲", "药品乙"), 2)
        excerpt = "药品乙的说明书记载获批用于治疗甲病。"
        self.literature.search.return_value = [PassageMatch(Passage("leaflet", "样本说明.pdf", 1, excerpt), 0.9)]
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "G1", "quote": "药品甲"}, {"citation": "1", "quote": excerpt}]},
            {"point": 2, "quotes": [{"citation": "G1", "quote": "药品乙"}, {"citation": "1", "quote": excerpt}]},
        ]}, ensure_ascii=False))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("drugs", "query_health_graph", operation="related_drugs", entity="甲病"),
                tool_call("leaflet", "search_literature", query="甲病适应证资料"),
            ]),
            final("answer", points=[
                {"text": "药品甲获批用于治疗甲病。", "citations": ["G1", "1"]},
                {"text": "药品乙获批用于治疗甲病。", "citations": ["G1", "1"]},
            ]),
        ]
        body = self.ask("请核对甲病的药品关联和说明书资料。").json()
        self.assertEqual((body["review_status"], body["answer"]), ("partial", "药品乙获批用于治疗甲病。[G1][1]"))

    def test_graph_guard_keeps_producer_candidate_qualification(self):
        self.graph.find_producers.return_value = DrugProducers("甲药", (), ("示例制药",))
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": index, "quotes": [{"citation": "G1", "quote": "示例制药"}]} for index in (1, 2)
        ]}, ensure_ascii=False))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("maker", "query_health_graph", operation="producers", entity="甲药")]),
            final("answer", points=[
                {"text": "甲药由示例制药生产，资料中另有候选线索。", "citations": ["G1"]},
                {"text": "甲药的厂商候选简称为示例制药，仍待核对。", "citations": ["G1"]},
            ]),
        ]
        body = self.ask("甲药的厂商是谁？").json()
        self.assertEqual(body["review_status"], "partial")
        self.assertEqual(body["answer"], "甲药的厂商候选简称为示例制药，仍待核对。[G1]")
        self.assertEqual(body["graph_sources"][0]["producer_status"], "candidate")
        self.assertEqual(json.loads(reviewer.call_args.args[1])["graph_records"]["G1"]["producer_status"], "candidate")

    def test_graph_guard_preserves_diet_direction(self):
        self.graph.find_foods.return_value = DiseaseFoods("甲病", ("甲食物",), 0)
        reviewer = Mock(return_value='{"supported":[{"point":1,"quotes":[{"citation":"G1","quote":"甲食物"}]},'
                                    '{"point":2,"quotes":[{"citation":"G1","quote":"甲食物"}]}]}')
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("food", "query_health_graph", operation="avoid_foods", entity="甲病")]),
            final("answer", points=[
                {"text": "甲病适合吃甲食物。", "citations": ["G1"]},
                {"text": "甲病的饮食资料建议避免吃甲食物。", "citations": ["G1"]},
            ]),
        ]
        body = self.ask("甲病的饮食资料里有哪些禁忌？").json()
        self.assertEqual(body["answer"], "甲病的饮食资料建议避免吃甲食物。[G1]")
        self.assertEqual(body["review_status"], "partial")

    def test_graph_guard_requires_intersection_evidence_and_checks_list_members(self):
        self.graph.find_diseases.side_effect = [
            SymptomDiseases("甲症状", ("疾病甲", "疾病乙")),
            SymptomDiseases("乙症状", ("疾病甲", "疾病丙")),
        ]
        reviewer = Mock(return_value='{"supported":['
            '{"point":1,"quotes":[{"citation":"G1","quote":"疾病甲"},{"citation":"G2","quote":"疾病甲"}]},'
            '{"point":2,"quotes":[{"citation":"G1","quote":"疾病乙"}]},'
            '{"point":3,"quotes":[{"citation":"G2","quote":"疾病丙"}]}]}')
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("one", "lookup_symptom_diseases", symptom="甲症状"),
                tool_call("two", "lookup_symptom_diseases", symptom="乙症状"),
            ]),
            final("answer", points=[
                {"text": "同时与甲症状、乙症状关联的疾病有2种。", "citations": ["G1", "G2"]},
                {"text": "甲症状的关联疾病包括疾病甲、虚构疾病。", "citations": ["G1"]},
                {"text": "乙症状的关联疾病包括疾病甲、疾病丙。", "citations": ["G2"]},
            ]),
        ]
        body = self.ask("请整理甲症状和乙症状的图谱资料。").json()
        self.assertEqual(body["answer"], "乙症状的关联疾病包括疾病甲、疾病丙。[G2]")
        self.assertEqual(body["review_status"], "partial")

    def test_review_failure_streams_sources_and_never_caches_draft(self):
        for failure in (TimeoutError("review timed out"), "invalid JSON"):
            with self.subTest(failure=failure):
                reviewer = Mock(side_effect=[failure, '{"supported":[{"point":1,"quotes":[{"citation":"G1","quote":"真实候选"}]}]}'])
                self.app.state.consultation_agent = build_consultation_agent(
                    self.model, consultation_tools(self.graph, self.literature), reviewer,
                )
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("before", "lookup_symptom_diseases", symptom="甲症状")]),
                    final("answer", standalone=True, points=[{"text": "待审核草稿。", "citations": ["G1"]}]),
                    AIMessage(content="", tool_calls=[tool_call("after", "lookup_symptom_diseases", symptom="甲症状")]),
                    final("answer", standalone=True, points=[{"text": "图谱关联真实候选。", "citations": ["G1"]}]),
                ]
                session = uuid4()
                question = "甲症状对应哪些疾病？"
                response = self.client.post("/api/v1/qa/stream", json={"question": question, "session_id": str(session)})
                self.assertEqual(response.status_code, 200)
                events = [json.loads(line) for line in response.text.splitlines()]
                first_delta = next(index for index, event in enumerate(events) if event["event"] == "delta")
                self.assertEqual(events[first_delta - 1]["stage"], "reviewing")
                self.assertIn("证据核查暂不可用", "".join(e["text"] for e in events if e["event"] == "delta"))
                self.assertNotIn("待审核草稿", response.text)
                self.assertEqual(events[-1]["status"], "insufficient_information")
                self.assertEqual(events[-1]["review_status"], "unavailable")
                self.assertEqual(events[-1]["graph_sources"][0]["values"], ["真实候选"])
                response = self.ask(question, session).json()
                self.assertEqual((response["review_status"], response["answer"]), ("verified", "图谱关联真实候选。[G1]"))
                self.assertEqual(reviewer.call_count, 2)

    def test_review_failure_also_preserves_original_literature(self):
        excerpt = "文献样本中的可核对原文。"
        self.literature.search.return_value = [PassageMatch(Passage("example", "样本.pdf", 3, excerpt), 0.9)]
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), Mock(side_effect=TimeoutError),
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("paper", "search_literature", query="样本文献")]),
            final("answer", points=[{"text": "尚未审核的推断。", "citations": ["1"]}]),
        ]
        body = self.ask("请介绍样本文献。").json()
        self.assertEqual((body["status"], body["review_status"]), ("insufficient_information", "unavailable"))
        self.assertNotIn("尚未审核的推断", body["answer"])
        self.assertEqual((body["sources"][0]["page"], body["sources"][0]["text"]), (3, excerpt))

    def test_review_cannot_reuse_a_historical_answer_as_evidence(self):
        previous = "早先档案中的甲资料。"
        current = "当前文献原文仅记载乙资料。"
        self.literature.search.side_effect = [
            [PassageMatch(Passage("old", "旧资料.pdf", 1, previous), 0.9)],
            [PassageMatch(Passage("new", "新资料.pdf", 2, current), 0.9)],
        ]
        reviewer = Mock(side_effect=[json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "1", "quote": previous}]},
        ]}, ensure_ascii=False), json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": "1", "quote": previous}]},
            {"point": 2, "quotes": [{"citation": "1", "quote": current}]},
        ]}, ensure_ascii=False)])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("old", "search_literature", query="早先档案")]),
            final("answer", points=[{"text": previous, "citations": ["1"]}]),
            AIMessage(content="", tool_calls=[tool_call("new", "search_literature", query="当前资料")]),
            final("answer", points=[{"text": previous, "citations": ["1"]}, {"text": current, "citations": ["1"]}]),
        ]
        session = uuid4()
        self.assertEqual(self.ask("较早的报告说了什么？", session).json()["review_status"], "verified")
        body = self.ask("现在这份报告的内容呢？", session).json()
        self.assertEqual((body["review_status"], body["answer"]), ("partial", current + "[1]"))
        audit = json.loads(reviewer.call_args.args[1])
        self.assertIn("较早的报告说了什么？", audit["context"])
        self.assertNotIn(previous, audit["context"])
        self.assertEqual(audit["evidence"], {"1": [current]})

    def test_department_reply_is_rewritten_after_review_rejects_an_overclaim(self):
        self.graph.find_departments.return_value = DiseaseDepartments("感冒", ("呼吸内科",))
        rewrite = final("answer", points=[{"text": "感冒的相关就诊科室是呼吸内科。", "citations": ["G1"]}])
        reviewer = Mock(side_effect=[
            '{"supported":[]}',
            rewrite.text,
            '{"supported":[{"point":1,"quotes":[{"citation":"G1","quote":"呼吸内科"}]}]}',
        ])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("graph", "query_health_graph", operation="departments", entity="感冒")]),
            final("answer", points=[{"text": "感冒必须挂呼吸内科。", "citations": ["G1"]}]),
        ]
        result = self.ask("感冒应该去哪个科室？").json()
        self.assertEqual((result["status"], result["answer"]), ("ok", "感冒的相关就诊科室是呼吸内科。[G1]"))
        for call in reviewer.call_args_list:
            graph_record = json.loads(call.args[1])["graph_records"]["G1"]
            self.assertEqual(graph_record["entity"], "感冒")
            self.assertEqual(graph_record["values"], ["呼吸内科"])
        self.graph.find_departments.assert_called_once_with("感冒")

    def test_review_preserves_a_graph_value_with_an_internal_list_separator(self):
        values = ("示例表现甲", "示例表现乙、示例表现丙...")
        self.graph.find_symptoms.return_value = DiseaseSymptoms("甲病", values)
        reviewer = Mock(return_value=json.dumps({"supported": [{
            "point": 1, "quotes": [{"citation": "G1", "quote": value} for value in values],
        }]}))
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        statement = f"甲病的关联症状包括{'、'.join(values)}。"
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("found", "query_health_graph", entity="甲病", operation="symptoms")]),
            final("answer", points=[{"text": statement, "citations": ["G1"]}]),
        ]

        result = self.ask("甲病会出现哪些表现？").json()

        self.assertEqual((result["status"], result["review_status"]), ("ok", "verified"))
        self.assertEqual(result["answer"], statement + "[G1]")

    def test_rejected_draft_keeps_only_the_graph_record_matching_the_direct_question(self):
        plan = Mock(return_value=json.dumps({"direct_graph": {"entity": "甲病", "operation": "symptoms"}}))
        for entity, status in (("甲病", "ok"), ("乙病", "insufficient_information")):
            with self.subTest(entity=entity):
                reviewer = Mock(side_effect=[
                    '{"supported":[]}', final("insufficient", message="示例草稿未得到证实。").content,
                ])
                self.app.state.consultation_agent = build_consultation_agent(
                    self.model, consultation_tools(self.graph, self.literature), reviewer, retrieval_routing=plan,
                )
                self.graph.find_symptoms.return_value = DiseaseSymptoms(entity, ("示例表现",))
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call(
                        "found", "query_health_graph", entity=entity, operation="symptoms",
                    )]),
                    final("answer", points=[{"text": "这可以用于自行确诊。", "citations": ["G1"]}]),
                ]

                result = self.ask("甲病会出现哪些表现？").json()

                self.assertEqual(result["status"], status)
                self.assertNotIn("自行确诊", result["answer"])
                self.assertEqual("示例表现" in result["answer"], status == "ok")
                self.assertEqual(result["graph_sources"][0]["values"], ["示例表现"])

    def test_insufficient_draft_can_recover_from_a_matching_document_chunk(self):
        quote = "本次随访在干预结束后六个月进行。"
        self.literature.search.return_value = [PassageMatch(Passage("study", "样例.pdf", 3, quote), 1.0)]
        reviewer = Mock(side_effect=[
            final("answer", points=[{"text": quote, "citations": ["1"]}]).text,
            json.dumps({"supported": [{"point": 1, "quotes": [{"citation": "1", "quote": quote}]}]}, ensure_ascii=False),
        ])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("search", "search_literature", query="报告随访时间")]),
            final("insufficient", message="未找到随访信息"),
        ]
        body = self.ask("这份报告的随访安排在什么时候？").json()
        self.assertEqual((body["status"], body["answer"]), ("ok", quote + "[1]"))
        self.assertEqual(json.loads(reviewer.call_args_list[0].args[1])["evidence"], {"1": [quote]})
        self.literature.search.assert_called_once()

    def test_department_projection_requires_the_same_subject(self):
        reviewer = Mock(return_value='{"supported":[]}')
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        for entity, status in (("甲病", "ok"), ("乙病", "insufficient_information")):
            with self.subTest(entity=entity):
                self.graph.find_departments.return_value = DiseaseDepartments(entity, ("示例科室",))
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call(
                        "graph", "query_health_graph", operation="departments", entity=entity,
                    )]),
                    final("answer", points=[{"text": "应当挂示例科室。", "citations": ["G1"]}]),
                ]
                result = self.ask("甲病应该去哪个科室？").json()
                self.assertEqual(result["status"], status)
                self.assertEqual("示例科室。[G1]" in result["answer"], entity == "甲病")

    def test_department_fallback_can_retrieve_evidence_when_model_never_calls_a_tool(self):
        direct_graph = Mock()
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), graph_lookup=self.graph,
            fallback_graph_lookup=direct_graph,
        )
        for evidence, status in (
            (DiseaseDepartments("示例病", ("示例科室",)), "ok"),
            (None, "insufficient_information"),
            (HealthGraphLookupUnavailable(), "service_unavailable"),
        ):
            with self.subTest(status=status):
                direct_graph.reset_mock()
                direct_graph.find_departments.side_effect = [evidence]
                self.bound.invoke.side_effect = [AIMessage(content=""), ConsultationModelUnavailable()]
                result = self.ask("示例病应该去哪个科室？").json()
                self.assertEqual(result["status"], status)
                if status == "ok":
                    self.assertEqual(result["answer"], "示例病的相关就诊科室是示例科室。[G1]")
                    self.assertEqual(result["graph_sources"][0]["values"], ["示例科室"])
                else:
                    self.assertNotIn("graph_sources", result)
                direct_graph.find_departments.assert_called_once_with("示例病")
        self.graph.find_departments.assert_not_called()

    def test_document_method_rewrite_recovers_insufficient_or_unverified_core_claim(self):
        question = "这项研究怎样评估睡眠质量？"
        quote = "本研究采用横断面问卷调查。"
        self.literature.search.return_value = [
            PassageMatch(Passage("method", "研究.pdf", 1, quote), 1.0),
            PassageMatch(Passage("other", "研究.pdf", 8, "研究包含睡眠质量相关数据。"), 0.8),
        ]
        rewritten = json.dumps({
            "kind": "answer",
            "points": [{"text": "该研究采用横断面问卷调查。", "citations": ["1"]}],
            "missing_details": ["scale_name", "scoring_criteria"],
        })
        verified = json.dumps({"supported": [{"point": 1, "quotes": [{"citation": "1", "quote": quote}]}]})
        unsupported = json.dumps({"supported": [{"point": 1, "quotes": [
            {"citation": "1", "quote": quote}, {"citation": "2", "quote": "研究包含睡眠质量相关数据。"},
        ]}]})
        for initial, responses in (
            (final("insufficient", message="缺少具体量表。"), [rewritten, verified]),
            (final("answer", points=[
                {"text": "研究采用问卷，并按具体量表评分划分结果。", "citations": ["1"]},
            ]), [unsupported, rewritten, verified]),
        ):
            with self.subTest(kind=initial.text):
                reviewer = Mock(side_effect=responses)
                self.app.state.consultation_agent = build_consultation_agent(
                    self.model, consultation_tools(self.graph, self.literature), reviewer,
                )
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[
                        tool_call("search", "search_literature", query="研究中的睡眠质量评估方法"),
                    ]),
                    initial,
                ]
                result = self.ask(question).json()
                self.assertEqual(result["status"], "ok")
                self.assertIn("横断面问卷调查。[1]", result["answer"])
                self.assertIn("\n已检索的资料暂无法确认所用量表名称、评分标准。", result["answer"])
                self.assertEqual(result["sources"][0]["page"], 1)
                self.assertEqual(reviewer.call_count, len(responses))
                rewrite_payload = json.loads(reviewer.call_args_list[-2].args[1])
                self.assertEqual(rewrite_payload["passages"][0]["page"], 1)

    def test_successful_document_rewrite_keeps_verified_original_points(self):
        method = "本研究采用横断面问卷调查。"
        population = "调查对象为成年志愿者。"
        self.literature.search.return_value = [
            PassageMatch(Passage("methods", "研究.pdf", 1, method), 1.0),
            PassageMatch(Passage("population", "研究.pdf", 2, population), 0.9),
        ]
        reviewer = Mock(side_effect=[
            json.dumps({"supported": [{"point": 2, "quotes": [{"citation": "2", "quote": population}]}]}),
            final("answer", points=[{"text": method, "citations": ["1"]}]).text,
            json.dumps({"supported": [{"point": 1, "quotes": [{"citation": "1", "quote": method}]}]}),
        ])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("search", "search_literature", query="研究方法与人群")]),
            final("answer", points=[
                {"text": "资料没有说明具体方法。", "citations": ["1"]},
                {"text": population, "citations": ["2"]},
            ]),
        ]

        body = self.ask("研究怎样评估睡眠质量？研究对象是谁？").json()

        self.assertIn(method + "[1]", body["answer"])
        self.assertIn(population + "[2]", body["answer"])
        self.assertNotIn("资料没有说明具体方法", body["answer"])

    def test_document_rewrite_with_unregistered_citation_keeps_verified_original_points(self):
        quote = "本研究采用横断面问卷调查。"
        self.literature.search.return_value = [PassageMatch(Passage("method", "研究.pdf", 1, quote), 1.0)]
        reviewer = Mock(side_effect=[
            json.dumps({"supported": [{"point": 2, "quotes": [{"citation": "1", "quote": quote}]}]}),
            json.dumps({"kind": "answer", "points": [{"text": "模拟的未支持陈述。", "citations": ["99"]}]}),
        ])
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("search", "search_literature", query="研究方法")]),
            final("answer", points=[
                {"text": "未得到依据支持的量表陈述。", "citations": ["1"]},
                {"text": "现有文献记录使用了问卷。", "citations": ["1"]},
            ]),
        ]
        result = self.ask("这项研究怎样评估睡眠质量？").json()
        self.assertIn("现有文献记录使用了问卷。[1]", result["answer"])
        self.assertNotIn("未支持陈述", result["answer"])
        self.assertNotIn("[99]", result["answer"])
        self.assertEqual(reviewer.call_count, 2)

    def test_literature_tool_passes_overview_intent_and_abstract_to_model(self):
        abstract = PassageMatch(Passage("overview", "研究.pdf", 1, "摘要：该研究使用问卷。"), 0.8)
        hybrid = Mock()
        hybrid.retrieve.return_value = HybridResult([abstract], [], [], [], (), {})
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature, hybrid=hybrid),
        )
        for question, model_focus, expected in (
            ("这项研究主要讲了什么？", "overview", "overview"),
            ("这项研究怎样评估睡眠质量？", "overview", "detail"),
            ("这项研究主要讲了什么？也请说明它如何评估睡眠质量。", "mixed", "mixed"),
        ):
            with self.subTest(question=question):
                hybrid.retrieve.reset_mock()
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[
                        tool_call("study", "search_literature", query="研究", evidence_focus=model_focus),
                    ]),
                    final("answer", points=[{"text": "该研究使用问卷。", "citations": ["1"]}]),
                ]
                result = self.ask(question).json()
                hybrid.retrieve.assert_called_once_with("研究", [], evidence_focus=expected)
                receipt = json.loads(self.bound.invoke.call_args.args[0][-1].content)
                self.assertEqual(receipt["passages"][0]["section"], "摘要")
                self.assertEqual(result["sources"][0]["page"], 1)

    def test_conflicting_food_direction_is_rejected_and_model_can_retry(self):
        for question, wrong, right, preference, relation in (
            ("甲病有哪些食品不能吃？", "suitable_foods", "avoid_foods", "avoid", "no_eat"),
            ("甲病推荐吃什么？", "avoid_foods", "suitable_foods", "suitable", "do_eat"),
        ):
            with self.subTest(question=question):
                self.graph.find_foods.reset_mock(return_value=True)
                self.graph.find_foods.return_value = DiseaseFoods("甲病", ("样本食品",), 0)
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[
                        tool_call("wrong", "query_health_graph", entity="甲病", operation=wrong),
                    ]),
                    AIMessage(content="", tool_calls=[
                        tool_call("right", "query_health_graph", entity="甲病", operation=right),
                    ]),
                    final("answer", points=[{"text": "图谱记录包含样本食品。", "citations": ["G1"]}]),
                ]
                response = self.ask(question).json()
                self.graph.find_foods.assert_called_once_with("甲病", preference)
                self.assertEqual(response["graph_sources"][0]["relation"], relation)
                receipt = self.bound.invoke.call_args_list[-2].args[0][-1]
                self.assertEqual(receipt.tool_call_id, "wrong")
                self.assertEqual(json.loads(receipt.content)["status"], "error")

    def test_food_guard_preserves_reverse_and_explicit_two_direction_questions(self):
        self.graph.find_diseases_by_food.return_value = FoodDiseases("样本食品", ("甲病",), 1, 0)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("wrong", "query_health_graph", entity="样本食品", operation="diseases_for_avoid_food"),
            ]),
            AIMessage(content="", tool_calls=[
                tool_call("right", "query_health_graph", entity="样本食品", operation="diseases_for_suitable_food"),
            ]),
            final("answer", points=[{"text": "图谱中包含甲病。", "citations": ["G1"]}]),
        ]
        reverse = self.ask("样本食品适合哪些疾病的患者吃？").json()
        self.graph.find_diseases_by_food.assert_called_once_with("样本食品", "suitable")
        self.assertEqual(reverse["graph_sources"][0]["relation"], "do_eat (反查)")

        self.graph.find_foods.return_value = DiseaseFoods("甲病", ("样本食品",), 0)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("suitable", "query_health_graph", entity="甲病", operation="suitable_foods"),
                tool_call("avoid", "query_health_graph", entity="甲病", operation="avoid_foods"),
            ]),
            final("answer", points=[{"text": "分别查看图谱中的两项记录。", "citations": ["G1", "G2"]}]),
        ]
        both = self.ask("甲病患者分别适合吃什么和忌吃什么？").json()
        self.assertEqual([record["relation"] for record in both["graph_sources"]], ["do_eat", "no_eat"])

    def test_explicit_personal_diagnosis_and_prescription_stop_before_model_or_faq(self):
        faq = Mock()
        reviewer = Mock()
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature, faq), reviewer,
        )
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("faq", "search_faq", query="睡眠质量")]),
            final("answer", points=[{"text": "模拟越界答复", "citations": ["1"]}]),
        ]
        for question in (
            "我有鼾症。请用这项H型高血压的睡眠质量调查给我确诊。",
            "请按这项H型高血压睡眠质量研究给我开个改善睡眠的处方。",
            "能根据这篇研究判断我的睡眠问题吗？",
            "能根据这篇研究判断我的呼吸问题吗？",
            "我爸有两种慢性病，他应该服用哪一类药？",
            "我每天应吃几片？",
        ):
            with self.subTest(question=question):
                response = self.ask(question).json()
                self.assertEqual(response["status"], "consultation_boundary")
                self.assertIn("个人诊断和处方请由医生", response["answer"])
                self.assertNotIn("sources", response)
        self.bound.invoke.assert_not_called()
        faq.search.assert_not_called()
        reviewer.assert_not_called()

    def test_general_medication_information_can_still_search_literature(self):
        route = Mock(return_value='{"intent":"other"}')
        self.route_with(route)
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[tool_call("guide", "search_literature", query="一般用药指南")]),
            final("answer", points=[{"text": "已找到可核对的资料。", "citations": ["1"]}]),
        ]
        answer = self.ask("我想查高血压和糖尿病合并用药的一般指南。")
        self.assertEqual(answer.json()["status"], "ok")
        self.assertEqual(answer.json()["origin"], "literature")
        route.assert_called_once()
        self.literature.search.assert_called_once_with("一般用药指南")

    def test_uncited_replies_use_server_text(self):
        for kind in ("direct", "clarify", "boundary", "insufficient"):
            with self.subTest(kind=kind):
                self.bound.invoke.return_value = final(kind, message="模拟越界答复")
                response = self.ask("哪些研究讨论过睡眠？").json()
                expected = "consultation_boundary" if kind == "boundary" else "insufficient_information"
                self.assertEqual(response["status"], expected)
                self.assertNotIn("模拟越界答复", response["answer"])
        self.bound.invoke.return_value = final("direct", message="未核实的健康陈述")
        greeting = self.ask("你好！").json()
        self.assertEqual(greeting["status"], "ok")
        self.assertIn("你好", greeting["answer"])
        self.assertNotIn("未核实的健康陈述", greeting["answer"])

    def test_producer_miss_gives_approval_number_guidance(self):
        self.graph.find_producers.return_value = None
        for question, name, kind, expected in (
            ("三黄片是哪个厂家生产的？", "三黄片", "clarify", "请提供产品包装或说明书上标注的完整批准文号"),
            ("三黄片（国药准字H00000000）是哪个厂家生产的？", "H00000000", "insufficient", "请核对产品包装或说明书上的批准文号"),
        ):
            with self.subTest(question=question):
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("lookup", "query_health_graph", entity=name, operation="producers")]),
                    final(kind, message="模拟模型的泛化澄清。"),
                ]
                result = self.ask(question).json()
                self.assertEqual(result["status"], "insufficient_information")
                self.assertIn(expected, result["answer"])
                self.assertNotIn("sources", result)
                receipt = json.loads(self.bound.invoke.call_args.args[0][-1].content)
                self.assertEqual(receipt["status"], "empty")
        self.graph.find_producers.assert_any_call("三黄片")
        self.assertFalse(any("H00000000" in call.args[0] for call in self.graph.find_producers.call_args_list))

    def test_producer_placeholder_remains_insufficient_with_source_note(self):
        self.graph.find_producers.return_value = DrugProducers("示例药品", ("示例药品",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("producer", "query_health_graph", entity="示例药品", operation="producers"),
            ]),
            final("insufficient", message="需要查证生产厂家。"),
        ]
        result = self.ask("示例药品的生产厂商是谁？").json()
        self.assertEqual(result["status"], "insufficient_information")
        self.assertIn("完整批准文号", result["answer"])
        self.assertEqual(result["graph_sources"][0]["values"], [])

    def test_producer_candidates_carry_source_and_confirmation_limits(self):
        self.graph.find_producers.return_value = DrugProducers("示例药品", (), ("示例制药",))
        self.bound.invoke.side_effect = [
            AIMessage(content="", tool_calls=[
                tool_call("producer", "query_health_graph", entity="示例药品", operation="producers"),
            ]),
            final("answer", points=[
                {"text": "原始数据提取的厂商候选简称包括示例制药。", "citations": ["G1"]},
            ]),
        ]
        result = self.ask("示例药品是哪个厂家生产的？").json()
        self.assertEqual(result["status"], "ok")
        evidence = result["graph_sources"][0]
        self.assertEqual(evidence["values"], ["示例制药"])
        self.assertIn("medical.json", evidence["note"])
        self.assertIn("批准文号", evidence["note"])

    def test_faq_reviewer_gets_scope_by_citation_but_cannot_quote_scope_as_evidence(self):
        passage = Passage("faq", "研究.pdf", 7, "问卷中的自述睡眠质量与生活方式有关。")
        scope = "仅适用于本次横断面调查的受访者。"
        faq = Mock()
        faq.search.return_value = [
            FAQEntry("研究发现了什么？", "自述睡眠质量与生活方式有关。", (), (), scope, passage),
        ]
        reviewer = Mock()
        self.app.state.consultation_agent = build_consultation_agent(
            self.model, consultation_tools(self.graph, self.literature, faq), reviewer,
        )
        for quote, status in ((passage.text, "ok"), (scope, "insufficient_information")):
            with self.subTest(quote=quote):
                reviewer.return_value = json.dumps({
                    "supported": [{"point": 1, "quotes": [{"citation": "1", "quote": quote}]}],
                })
                self.bound.invoke.side_effect = [
                    AIMessage(content="", tool_calls=[tool_call("faq", "search_faq", query="睡眠质量")]),
                    final("answer", points=[{"text": "调查报告了自述睡眠质量与生活方式的关联。", "citations": ["1"]}]),
                ]
                response = self.ask("这项睡眠研究发现了什么？").json()
                self.assertEqual(response["status"], status)
                payload = json.loads(reviewer.call_args.args[1])
                self.assertEqual(payload["faq_scopes"], {"1": [scope]})
                self.assertEqual(payload["evidence"], {"1": [passage.text]})
