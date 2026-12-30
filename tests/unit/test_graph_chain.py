import json
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from health_qa.application.agents.consultation_agent import build_consultation_agent
from health_qa.application.agents.consultation_tools import consultation_tools
from health_qa.domain.health_graph import DiseaseComplications, DiseaseDrugs, DrugProducers, ProducerDrugs
from health_qa.interfaces.api.qa import router

PARTS = ("感冒咳嗽可能有哪些并发症", "推荐吃什么药", "这些药都是哪些厂家生产的", "这些厂家有什么别的药品")
QUESTION = "？".join(PARTS) + "？"
OPS = ("complications", "related_drugs", "producers", "other_drugs_for_producers")


def full_plan(parts=PARTS, entity="感冒"):
    return {"graph_steps": [
        {"question": part, "operation": op, **({"entity": entity} if i < 2 else {"from_step": i})}
        for i, (part, op) in enumerate(zip(parts, OPS))
    ]}


class GraphChainTest(unittest.TestCase):
    def setUp(self):
        self.graph = Mock()
        self.graph.find_disease_in_symptom_phrase.return_value = None
        self.graph.find_complications.return_value = DiseaseComplications("感冒", ("并发甲",))
        self.graph.find_drugs.return_value = DiseaseDrugs("感冒", ("药甲", "药乙"), 2)
        self.graph.find_producers_for_drugs.return_value = {"药甲": DrugProducers("药甲", (), ("厂甲",))}
        self.route = Mock()
        app = FastAPI()
        app.include_router(router)
        app.state.qa_agent_enabled = True
        app.state.consultation_agent = build_consultation_agent(
            Mock(), consultation_tools(self.graph, Mock()), graph_lookup=self.graph, retrieval_routing=self.route)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def ask(self, question, *plans):
        self.route.side_effect = [json.dumps(p, ensure_ascii=False) for p in plans]
        return self.client.post("/api/v1/qa", json={"question": question}).json()

    def test_incomplete_legacy_route_replanned_for_all_four_questions(self):
        self.graph.find_drugs_for_producers.return_value = {
            "厂甲": ProducerDrugs("厂甲", ("别药", "药甲", "药乙"), ())}
        result = self.ask(QUESTION, {"intent": "other", "producer_disease": "感冒"}, full_plan())
        self.assertIn("并发甲", result["answer"])
        self.assertIn("别药", result["answer"])
        self.graph.find_drugs_for_producers.assert_called_once_with(("厂甲",))
        refs = result["graph_sources"]
        self.assertEqual([r["id"] for r in refs], ["G1", "G2", "G3", "G4"])
        self.assertEqual(refs[-1]["values"], ["别药"])
        self.assertIn("候选", result["answer"])

    def test_no_manufacturer_skips_reverse_lookup_without_losing_independent_data(self):
        self.graph.find_producers_for_drugs.return_value = {}
        body = self.ask(QUESTION, full_plan())
        self.graph.find_drugs_for_producers.assert_not_called()
        self.assertEqual(body["status"], "insufficient_information")
        self.assertIn("并发甲", body["answer"])
        self.assertIn("第 3 项", body["answer"])
        self.assertEqual(len(body["graph_sources"]), 2)

    def test_reverse_failure_preserves_cited_earlier_answers(self):
        from health_qa.domain.health_graph import HealthGraphLookupUnavailable
        self.graph.find_drugs_for_producers.side_effect = HealthGraphLookupUnavailable()
        body = self.ask(QUESTION, full_plan())
        self.assertEqual(body["status"], "insufficient_information")
        self.assertIn("暂时无法查询", body["answer"])
        self.assertEqual([r["id"] for r in body["graph_sources"]], ["G1", "G2", "G3"])

    def test_only_seed_drugs_are_not_reported_as_other_drugs(self):
        self.graph.find_drugs_for_producers.return_value = {"厂甲": ProducerDrugs("厂甲", ("药乙",), ("药甲",))}
        body = self.ask(QUESTION, full_plan())
        self.assertEqual(body["status"], "insufficient_information")
        self.assertIn("未查到", body["answer"])
        self.assertEqual(len(body["graph_sources"]), 3)

    def test_missing_independent_result_does_not_block_dependency_chain(self):
        self.graph.find_complications.return_value = None
        self.graph.find_producers_for_drugs.return_value = {"药乙": DrugProducers("药乙", ("厂乙",))}
        self.graph.find_drugs_for_producers.return_value = {"厂乙": ProducerDrugs("厂乙", ("新药",), ("待核药",))}
        body = self.ask(QUESTION, full_plan())
        self.assertEqual(body["status"], "insufficient_information")
        self.assertEqual([(r["values"], r["producer_status"]) for r in body["graph_sources"][-2:]],
                         [(["新药"], "recorded"), (["待核药"], "candidate")])

    def test_another_disease_and_an_independent_check_instead_of_complications(self):
        from health_qa.domain.health_graph import DiseaseChecks
        parts = ("请查甲病的检查项目", "相关药品呢", "谁制造上述药物", "这些企业另有什么药")
        plan = full_plan(parts, "甲病")
        plan["graph_steps"][0]["operation"] = "checks"
        self.graph.find_checks.return_value = DiseaseChecks("甲病", ("检查甲",))
        self.graph.find_drugs.return_value = DiseaseDrugs("甲病", ("药甲",), 1)
        self.graph.find_drugs_for_producers.return_value = {"厂甲": ProducerDrugs("厂甲", (), ("药丁",))}
        result = self.ask("，".join(parts), plan)
        self.assertEqual(result["status"], "ok")
        self.assertIn("检查甲", result["answer"])
        self.assertIn("药丁", result["answer"])
        self.graph.find_complications.assert_not_called()

    def test_invalid_plan_twice_preserves_known_parts_without_claiming_completion(self):
        short = {"producer_disease": "感冒"}
        result = self.ask(QUESTION, short, short)
        self.assertEqual(result["status"], "insufficient_information")
        self.assertIn("厂甲", result["answer"])
        self.assertIn("未能完整识别", result["answer"])

    def test_planner_rejects_invented_input_and_incompatible_dependency(self):
        from health_qa.application.agents.retrieval_routing import parse_retrieval_plan
        for index, changes in ((0, {"entity": "额外编造的疾病"}), (2, {"from_step": 1}), (2, {"from_step": 4}),
                               (3, {"entity": "某厂商"}), (0, {"question": "并发症"})):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                plan = full_plan()
                plan["graph_steps"][index].update(changes)
                parse_retrieval_plan(QUESTION, plan)


    def test_unmatched_combined_name_uses_one_verified_disease_for_both_root_questions(self):
        self.graph.find_complications.side_effect = lambda name: (
            DiseaseComplications("感冒", ("并发甲",)) if name == "感冒" else None)
        self.graph.find_disease_in_symptom_phrase.return_value = "感冒"
        self.graph.find_producers_for_drugs.return_value = {"药甲": DrugProducers("药甲", (), ("厂甲",))}
        self.graph.find_drugs_for_producers.return_value = {"厂甲": ProducerDrugs("厂甲", (), ("药丁",))}
        body = self.ask(QUESTION, full_plan(entity="感冒咳嗽"))
        self.assertEqual(body["status"], "ok")
        self.assertIn("并发甲", body["answer"])
        self.assertIn("按「感冒」", body["answer"])
        self.assertIn("药丁", body["answer"])
        self.graph.find_disease_in_symptom_phrase.assert_called_once_with("感冒咳嗽")
        self.graph.find_drugs.assert_called_once_with("感冒", limit=30)
