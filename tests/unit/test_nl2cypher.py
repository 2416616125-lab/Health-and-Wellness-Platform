import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from health_qa.domain.health_graph import HealthGraphLookupUnavailable
from health_qa.infrastructure.graph.health import Neo4jHealthGraphLookup
from health_qa.infrastructure.graph.nl2cypher import NL2CypherReader, TASKS, validate_cypher


DRUGS = (
    "MATCH (d:Disease {name: $disease})-[:command_drug|recommand_drug]->(m:Drug) "
    "RETURN DISTINCT d.name AS disease, m.name AS drug_name"
)
PRODUCERS = (
    "MATCH (m:Drug)-[r:drugs_of]->(p:Producer|ProducerDataStatus) WHERE m.name IN $drugs "
    "RETURN m.name AS drug, p.name AS producer, labels(p) AS producer_kinds, r.status AS producer_status"
)


class NL2CypherTest(unittest.TestCase):
    def setUp(self):
        self.driver = Mock()
        self.model = Mock(return_value=json.dumps({"cypher": DRUGS}))
        self.reader = NL2CypherReader(self.driver, "test", self.model)
        self.graph = Neo4jHealthGraphLookup(self.driver, "test", generated_read=self.reader.query)

    def test_validated_query_is_cached_and_bound_to_fresh_values(self):
        summary = SimpleNamespace(query_type="r")
        self.driver.execute_query.side_effect = [
            ([], summary, ["disease", "drug_name"]),
            ([{"disease": "甲病", "drug_name": "乙药"}, {"disease": "甲病", "drug_name": "甲药"}], summary, []),
            ([], summary, []),
        ]
        related = self.graph.find_drugs("甲病", limit=1)
        self.assertEqual((related.drugs, related.total), (("乙药",), 2))
        self.assertIsNone(self.graph.find_drugs("不在测试库的疾病"))
        self.model.assert_called_once()
        self.assertNotIn("甲病", self.model.call_args.args[1])
        explain, first, second = self.driver.execute_query.call_args_list
        self.assertTrue(explain.args[0].text.startswith("EXPLAIN "))
        self.assertEqual(first.args[0].text, DRUGS)
        self.assertEqual(first.kwargs["parameters_"], {"disease": "甲病"})
        self.assertEqual(second.kwargs["parameters_"], {"disease": "不在测试库的疾病"})
        self.assertTrue(all(call.kwargs["routing_"] == "r" for call in (explain, first, second)))

    def test_rejected_query_never_executes_and_does_not_use_legacy_template(self):
        queries = (
            DRUGS + " DELETE d",
            DRUGS + "; RETURN 1",
            "MATCH (d:Disease) CALL procedure(d) RETURN d.name AS drug_name",
            "MATCH (d:Disease)-[:command_drug|recommand_drug]->(m) WHERE d.name = $disease "
            "RETURN d.name AS disease, m.name AS drug_name",
            DRUGS.replace("{name: $disease}", ""),
        )
        for statement in queries:
            with self.subTest(statement=statement):
                self.model.return_value = json.dumps({"cypher": statement})
                with self.assertRaises(HealthGraphLookupUnavailable):
                    self.graph.find_drugs("感冒")
                self.driver.execute_query.assert_not_called()

    def test_db_must_confirm_read_only_plan_and_columns(self):
        self.driver.execute_query.return_value = ([], SimpleNamespace(query_type="rw"), ["disease", "drug_name"])
        with self.assertRaises(HealthGraphLookupUnavailable):
            self.graph.find_drugs("感冒")
        self.assertEqual(self.driver.execute_query.call_count, 2)
        self.assertTrue(all(call.args[0].text.startswith("EXPLAIN ")
                            for call in self.driver.execute_query.call_args_list))

    def test_manufacturer_data_preserves_raw_status_and_reuses_drug_names(self):
        self.model.return_value = json.dumps({"cypher": PRODUCERS})
        summary = SimpleNamespace(query_type="r")
        self.driver.execute_query.side_effect = [
            ([], summary, ["drug", "producer", "producer_kinds", "producer_status"]),
            ([
                {"drug": "示例药", "producer": "待核实简称", "producer_kinds": ["Producer"], "producer_status": "candidate"},
                {"drug": "示例药", "producer": "已记录厂商", "producer_kinds": ["Producer"], "producer_status": None},
                {"drug": "示例药", "producer": "资料不足", "producer_kinds": ["ProducerDataStatus"], "producer_status": None},
            ], summary, []),
        ]
        result = self.graph.find_producers_for_drugs(("示例药",))["示例药"]
        self.assertEqual(result.producers, ("已记录厂商",))
        self.assertEqual(result.candidate_producers, ("待核实简称",))
        self.assertEqual(self.driver.execute_query.call_args.kwargs["parameters_"], {"drugs": ["示例药"]})
        with self.assertRaises(ValueError):
            validate_cypher(PRODUCERS.replace("r.status AS producer_status", "null AS producer_status"),
                            TASKS["producers"], {"drugs": ["示例药"]})

    def test_reverse_producer_lookup_is_bound_to_observed_producers_and_preserves_edge_status(self):
        statement = PRODUCERS.replace("Producer|ProducerDataStatus", "Producer").replace("m.name IN $drugs", "p.name IN $producers")
        self.model.return_value = json.dumps({"cypher": statement})
        cols = TASKS["drugs_for_producers"].columns.split()
        def row(drug, status):
            return dict(zip(cols, (drug, "厂甲", ["Producer"], status)))
        summary = SimpleNamespace(query_type="r")
        self.driver.execute_query.side_effect = [
            ([], summary, cols), ([row("药甲", None), row("药甲", "candidate"), row("药乙", "candidate")], summary, cols),
        ]
        result = self.graph.find_drugs_for_producers(("厂甲",))["厂甲"]
        self.assertEqual((result.drugs, result.candidate_drugs), (("药甲",), ("药乙",)))
        self.assertEqual(self.driver.execute_query.call_args.kwargs["parameters_"], {"producers": ["厂甲"]})

    def test_multi_symptom_query_cannot_limit_the_intersection_input(self):
        query = (
            "MATCH (d:Disease)-[:has_symptom]->(s:Symptom) WHERE s.name IN $symptoms "
            "RETURN s.name AS symptom, collect(DISTINCT d.name)[..10] AS diseases"
        )
        with self.assertRaisesRegex(ValueError, "complete sets"):
            validate_cypher(query, TASKS["diseases"], {"symptoms": ["头晕", "腹痛"]})

    def test_food_conflicts_are_filtered_from_both_lookup_directions(self):
        for task in ("foods", "diseases_by_food"):
            with self.subTest(task=task):
                anchor = "d.name = $disease" if task == "foods" else "f.name = $food"
                self.model.return_value = json.dumps({"cypher":
                    f"MATCH (d:Disease)-[r:do_eat|no_eat]->(f:Food) WHERE {anchor} "
                    "RETURN d.name AS disease, f.name AS food, type(r) AS relation"
                })
                summary = SimpleNamespace(query_type="r")
                self.driver.execute_query.side_effect = [
                    ([], summary, ["disease", "food", "relation"]),
                    ([
                        {"disease": "甲病", "food": "甲食物", "relation": "do_eat"},
                        {"disease": "甲病", "food": "甲食物", "relation": "no_eat"},
                    ], summary, []),
                ]
                if task == "foods":
                    result = self.graph.find_foods("甲病", "suitable")
                    self.assertEqual(result.foods, ())
                else:
                    result = self.graph.find_diseases_by_food("甲食物", "avoid")
                    self.assertEqual(result.diseases, ())
                self.assertEqual(result.conflict_count, 1)

    def test_relationship_direction_is_checked_even_if_cypher_would_compile(self):
        reversed_drugs = DRUGS.replace("-[:command_drug|recommand_drug]->", "<-[:command_drug|recommand_drug]-")
        with self.assertRaisesRegex(ValueError, "direction"):
            validate_cypher(reversed_drugs, TASKS["drugs"], {"disease": "感冒"})
        complications = (
            "MATCH (a:Disease)-[:acompany_with]->(b:Disease {name:$disease}) "
            "RETURN b.name AS disease, collect(a.name) AS complications"
        )
        with self.assertRaisesRegex(ValueError, "source disease"):
            validate_cypher(complications, TASKS["complications"], {"disease": "高血压"})

    def test_reverse_lookup_returns_the_full_sorted_distinct_list(self):
        cypher = (
            "MATCH (d:Disease)-[:need_check]->(c:Check {name:$check}) "
            "RETURN c.name AS check_name, d.name AS disease"
        )
        self.model.return_value = json.dumps({"cypher": cypher})
        summary = SimpleNamespace(query_type="r")
        rows = [{"check_name": "检查甲", "disease": f"疾病{i:02d}"} for i in reversed(range(12))]
        self.driver.execute_query.side_effect = [
            ([], summary, ["check_name", "disease"]),
            (rows + rows[:2], summary, []),
        ]
        result = self.graph.find_diseases_by_check("检查甲")
        self.assertEqual(result.total, 12)
        self.assertEqual(result.diseases, tuple(f"疾病{i:02d}" for i in range(12)))
