import json
import unittest
from unittest.mock import Mock

from health_qa.application.agents.evidence_review import verify_claims
from health_qa.application.agents.graph_fact_check import graph_fact_issue
from health_qa.application.answers import GraphEvidence
from health_qa.application.drug_producer_qa import RELATED_DRUG_RELATION


class EvidenceReviewTest(unittest.TestCase):
    def test_valid_claims_survive_a_malformed_sibling_and_equivalent_citation_format(self):
        points = [
            {"text": "原文记录随访12周。", "citations": ["1"]},
            {"text": "该材料还有其他结论。", "citations": ["1"]},
            {"text": "库中列出示例检查。", "citations": ["G1"]},
        ]
        payload = json.dumps({"supported": [
            {"point": 1, "quotes": [{"citation": 1, "quote": "本研究的随访时间为12周。"}]},
            {"point": 2, "quotes": [{"citation": "1"}]},
            {"point": 3, "quotes": [{"citation": "[G1]", "quote": "示例检查"}]},
            {"point": 99, "quotes": [{"citation": "1", "quote": "本研究的随访时间为12周。"}]},
        ]})
        reviewer = Mock(return_value=f"```json\n{payload}\n```")
        result = verify_claims("请核对研究随访时间和检查。", points,
                               {"1": ("本研究的随访时间为12周。",), "G1": ("示例检查",)}, reviewer)
        self.assertEqual(result, {1: ("1",), 3: ("G1",)})

    def test_pdf_typography_and_short_units_match_without_matching_part_of_a_number(self):
        points = [
            {"text": "本研究随访12周。", "citations": ["1"]},
            {"text": "原文采用PSQI评估。", "citations": ["1"]},
            {"text": "另项研究随访12周。", "citations": ["2"]},
            {"text": "原文未使用另一种方法。", "citations": ["1"]},
        ]
        reviewer = Mock(return_value=json.dumps({"supported": [
            {"point": number, "quotes": [{"citation": citation, "quote": quote}]}
            for number, citation, quote in ((1, "1", "12周"), (2, "1", "PSQI"), (3, "2", "12周"), (4, "1", "未"))
        ]}))
        result = verify_claims("查阅随访时间与研究方法。", points, {
            "1": ("采用ＰＳＱＩ评估，随访１２周。",), "2": ("另一组随访112周。",),
        }, reviewer)
        self.assertEqual(result, {1: ("1",), 2: ("1",)})

    def test_invalid_additional_citation_never_counts_as_support_for_that_claim(self):
        points = [{"text": "文献支持该说法。", "citations": ["1"]}]
        reviewer = Mock(return_value=json.dumps({"supported": [{"point": 1, "quotes": [
            {"citation": "1", "quote": "样本原文"}, {"citation": "2", "quote": "其他原文"},
        ]}]}))
        self.assertEqual(verify_claims("核对文献", points, {"1": ("样本原文",), "2": ("其他原文",)}, reviewer), {})

    def test_graph_producer_candidate_list_can_be_qualified_after_the_names(self):
        evidence = (GraphEvidence("G1", "示例片", "drugs_of", ("甲厂", "乙厂"), 2, producer_status="candidate"),)
        self.assertIsNone(graph_fact_issue("示例片的厂商资料包括甲厂、乙厂，均为候选简称。", evidence, ()))
        self.assertEqual(graph_fact_issue("示例片由甲厂生产，乙厂仍是候选简称。", evidence, ()),
                         "producer_candidate_promoted")

    def test_candidate_check_does_not_block_an_independent_document_fact(self):
        evidence = (GraphEvidence("G1", "示例片", "drugs_of", ("甲厂",), 1, producer_status="candidate"),)
        quote = "文献讨论了该制剂的存放条件。"
        self.assertIsNone(graph_fact_issue("示例片的候选厂商简称为甲厂。" + quote, evidence, (quote,)))

    def test_lists_use_conjunctions_and_count_the_explicit_subset(self):
        evidence = (GraphEvidence("G1", "示例病", RELATED_DRUG_RELATION, ("药甲", "药乙", "药丙"), 3),)
        self.assertIsNone(graph_fact_issue("示例病本次列出2项关联药品，包括药甲以及药乙。", evidence, ()))
        self.assertEqual(graph_fact_issue("示例病本次列出3项关联药品，包括药甲以及药乙。", evidence, ()),
                         "graph_count_mismatch")
        self.assertEqual(graph_fact_issue("示例病关联药品包括药甲、药乙以及虚构药品。", evidence, ()),
                         "unknown_graph_list_item")

    def test_intersection_is_scoped_to_the_sentence_that_uses_it(self):
        evidence = (
            GraphEvidence("G1", "表现甲", "has_symptom (反查)", ("病甲", "病乙", "病丙"), 3),
            GraphEvidence("G2", "表现甲、表现乙", "symptom_intersection", ("病甲",), 1),
        )
        statement = "两项表现的共同关联为病甲。表现甲的关联疾病包括病甲、病乙、病丙。"
        self.assertIsNone(graph_fact_issue(statement, evidence, ()))

    def test_diet_directions_can_coexist_but_cannot_be_swapped(self):
        evidence = (
            GraphEvidence("G1", "示例病", "do_eat", ("甲食物",), 1),
            GraphEvidence("G2", "示例病", "no_eat", ("乙食物",), 1),
        )
        self.assertIsNone(graph_fact_issue("示例病宜吃甲食物，应避免吃乙食物。", evidence, ()))
        self.assertEqual(graph_fact_issue("示例病宜吃乙食物，应避免吃甲食物。", evidence, ()),
                         "diet_direction_conflict")

    def test_a_free_text_graph_field_is_not_treated_as_a_structured_list(self):
        evidence = (GraphEvidence("G1", "示例病", "cause", ("资料记录了诱因甲与诱因乙。",), 1),)
        statement = "示例病的病因资料列出两项线索，包括诱因甲、诱因乙。"
        self.assertIsNone(graph_fact_issue(statement, evidence, ()))
