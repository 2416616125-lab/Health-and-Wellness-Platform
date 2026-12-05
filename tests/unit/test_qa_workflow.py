import unittest
from unittest.mock import Mock

from health_qa.application.agents.qa_workflow import build_qa_workflow
from health_qa.application.graph_qa import graph_question_target
from health_qa.domain.literature import LiteratureSearchUnavailable, LiteratureSummaryUnavailable, Passage, PassageMatch
from health_qa.domain.health_graph import (
    CheckDiseases,
    DiseaseCause,
    DiseaseChecks,
    DiseaseComplications,
    DiseaseDepartments,
    DiseaseDescription,
    DiseaseDrugs,
    DiseaseFoods,
    DiseasePrevention,
    DiseaseSymptoms,
    DiseaseSusceptibility,
    DiseaseTreatment,
    DrugDiseases,
    DrugProducers,
    FoodDiseases,
    HealthGraphLookupUnavailable,
    SymptomDiseases,
)


class CombinedQuestionTest(unittest.TestCase):
    def setUp(self):
        self.graph = Mock()
        self.graph.find_symptoms.return_value = DiseaseSymptoms("示例病", ("示例症状",))
        self.graph.find_checks.return_value = DiseaseChecks("示例病", ("示例检查",))
        self.literature = Mock()
        self.sources = [PassageMatch(Passage("id", "样例.pdf", 2, "研究采用问卷调查。"), 0.8)]
        self.literature.search.return_value = self.sources
        self.summarizer = Mock()
        self.summarizer.summarize.return_value = "研究采用问卷调查。[1]"
        self.workflow = build_qa_workflow(self.graph, self.literature, self.summarizer)

    def ask(self, question):
        return self.workflow.invoke({"question": question})["answer"]

    def test_combines_both_sources_after_summary_and_preserves_citation(self):
        question = "示例病有哪些症状？另外，查文献：这项研究用了什么方法？"
        events = list(self.workflow.stream({"question": question}, stream_mode="updates"))
        outputs = [event["compose_answer"]["answer"] for event in events if "compose_answer" in event]
        self.assertEqual(len(outputs), 1)
        result = outputs[0]
        self.assertEqual(result.status, "ok")
        self.assertIn("【知识图谱】", result.answer)
        self.assertIn("示例症状", result.answer)
        self.assertIn("【文献】\n研究采用问卷调查。[1]", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_symptoms.assert_called_once_with("示例病")
        self.summarizer.summarize.assert_called_once_with("这项研究用了什么方法？", self.sources)

    def test_keeps_other_source_when_either_lookup_fails(self):
        question = "查文献：这项研究用了什么方法？；示例病有哪些症状？"
        self.graph.find_symptoms.side_effect = HealthGraphLookupUnavailable
        result = self.ask(question)
        self.assertEqual(result.status, "ok")
        self.assertIn("健康知识库暂时无法访问", result.answer)
        self.assertEqual(result.sources, self.sources)

        self.graph.find_symptoms.side_effect = None
        self.literature.search.side_effect = LiteratureSearchUnavailable
        result = self.ask(question)
        self.assertEqual(result.status, "ok")
        self.assertIn("文献检索暂时不可用", result.answer)
        self.assertIn("示例症状", result.answer)

        self.graph.find_symptoms.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask(question).status, "service_unavailable")

    def test_single_source_questions_keep_previous_shape(self):
        self.assertIsNone(self.ask("示例病有哪些症状？").sources)
        self.literature.search.assert_not_called()
        result = self.ask("查文献：这项研究用了什么方法？")
        self.assertEqual(result.answer, "研究采用问卷调查。[1]")
        self.assertEqual(result.sources, self.sources)

    def test_combines_check_lookup_with_literature(self):
        result = self.ask("示例病需要做哪些检查？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(result.status, "ok")
        self.assertIn("检查项目包括示例检查", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_checks.assert_called_once_with("示例病")
        self.graph.find_symptoms.assert_not_called()

    def test_check_lookup_handles_missing_results_and_errors(self):
        self.graph.find_checks.return_value = None
        result = self.ask("示例病有哪些相关检查？")
        self.assertEqual(result.status, "insufficient_information")

        self.literature.search.return_value = []
        self.graph.find_checks.side_effect = HealthGraphLookupUnavailable
        result = self.ask("示例病的检查项目有哪些？")
        self.assertEqual(result.status, "service_unavailable")

    def test_reverse_check_routes_to_check_lookup_and_preserves_literature(self):
        self.graph.find_diseases_by_check.return_value = CheckDiseases("示例检查", ("示例病",), 11)
        result = self.ask("示例检查这项检查与哪些疾病有关？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(result.status, "ok")
        self.assertIn("相关的疾病包括示例病", result.answer)
        self.assertIn("另有10种相关疾病未列出", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_diseases_by_check.assert_called_once_with("示例检查")
        self.graph.find_diseases.assert_not_called()

    def test_reverse_check_handles_missing_results_and_errors(self):
        self.graph.find_diseases_by_check.return_value = None
        self.assertEqual(self.ask("示例检查这项检查对应哪些疾病？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_diseases_by_check.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例检查能检查哪些疾病？").status, "service_unavailable")

    def test_food_questions_keep_suitable_and_avoid_separate(self):
        self.graph.find_foods.side_effect = [
            DiseaseFoods("示例病", ("食物甲",), 1),
            DiseaseFoods("示例病", ("食物乙",), 0),
        ]
        suitable = self.ask("请问，示例病患者在饮食上能吃什么？")
        avoid = self.ask("示例病有哪些食物不适合吃？")
        self.assertIn("适宜食物：食物甲", suitable.answer)
        self.assertIn("1项食物记录存在冲突", suitable.answer)
        self.assertIn("应避免食物：食物乙", avoid.answer)
        self.assertEqual(
            [call.args for call in self.graph.find_foods.call_args_list],
            [("示例病", "suitable"), ("示例病", "avoid")],
        )

    def test_food_lookup_handles_conflict_only_and_database_error(self):
        self.graph.find_foods.return_value = DiseaseFoods("示例病", (), 2)
        answer = self.ask("示例病有什么饮食禁忌？")
        self.assertEqual(answer.status, "insufficient_information")
        self.assertIn("2项食物记录存在冲突", answer.answer)
        self.literature.search.return_value = []
        self.graph.find_foods.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例病吃什么好？").status, "service_unavailable")

    def test_reverse_food_keeps_diet_intents_and_counts_separate(self):
        self.graph.find_diseases_by_food.side_effect = [
            FoodDiseases("示例食物", ("示例病甲",), 12, 2),
            FoodDiseases("示例食物", ("示例病乙",), 1, 2),
        ]
        suitable = self.ask("示例食物这类食物适合哪些疾病的患者吃？")
        avoid = self.ask("哪些疾病的患者应避免吃示例食物？")
        self.assertIn("适宜食物：示例病甲", suitable.answer)
        self.assertIn("另有11种相关疾病未列出", suitable.answer)
        self.assertIn("另有2种疾病的食物记录存在冲突", suitable.answer)
        self.assertIn("应避免食物：示例病乙", avoid.answer)
        self.assertEqual(
            [call.args for call in self.graph.find_diseases_by_food.call_args_list],
            [("示例食物", "suitable"), ("示例食物", "avoid")],
        )
        self.graph.find_foods.assert_not_called()

    def test_reverse_food_handles_conflict_only_and_database_error(self):
        self.graph.find_diseases_by_food.return_value = FoodDiseases("示例食物", (), 0, 2)
        result = self.ask("示例食物不适合哪些疾病的患者吃？")
        self.assertEqual(result.status, "insufficient_information")
        self.assertIn("2种疾病的食物记录存在冲突", result.answer)
        self.literature.search.return_value = []
        self.graph.find_diseases_by_food.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例食物适合哪些疾病的患者吃？").status, "service_unavailable")

    def test_drug_lookup_returns_graph_records_in_combined_questions(self):
        names = tuple(f"示例药品{i:02d}" for i in range(10))
        self.graph.find_drugs.return_value = DiseaseDrugs("示例病", names, 12)
        answer = self.ask("示例病的相关药物有哪些？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(answer.status, "ok")
        self.assertIn("相关药品名称包括" + "、".join(names), answer.answer)
        self.assertIn("另有2条药品名称记录未列出", answer.answer)
        self.assertEqual(answer.sources, self.sources)
        self.graph.find_drugs.assert_called_once_with("示例病")

    def test_drug_lookup_handles_unknown_disease_and_database_error(self):
        self.graph.find_drugs.return_value = None
        self.assertEqual(self.ask("示例病有哪些相关药品？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_drugs.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例病有哪些相关药品？").status, "service_unavailable")

    def test_reverse_drug_lookup_keeps_citations_in_combined_answer(self):
        names = tuple(f"示例病{i:02d}" for i in range(10))
        self.graph.find_diseases_by_drug.return_value = DrugDiseases("示例药品", names, 11)
        answer = self.ask("示例药品这款药对应哪些疾病？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(answer.status, "ok")
        self.assertIn("与示例药品关联的疾病包括" + "、".join(names), answer.answer)
        self.assertIn("另有1种相关疾病未列出", answer.answer)
        self.assertEqual(answer.sources, self.sources)
        self.graph.find_diseases_by_drug.assert_called_once_with("示例药品")
        self.graph.find_diseases.assert_not_called()

    def test_reverse_drug_handles_unknown_record_and_database_error(self):
        self.graph.find_diseases_by_drug.return_value = None
        self.assertEqual(self.ask("药品：示例药品关联哪些疾病？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_diseases_by_drug.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例药品这款药与哪些疾病有关？").status, "service_unavailable")

    def test_description_question_uses_excerpt_and_keeps_literature_sources(self):
        first_sentence = "说明" * 109 + "。"
        description = first_sentence + " 后续文字" * 85
        self.graph.find_description.return_value = DiseaseDescription("示例病", description)
        result = self.ask("示例病是什么病？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(result.status, "ok")
        self.assertIn("示例病的知识库简介：\n" + first_sentence + "…", result.answer)
        self.assertNotIn("后续文字", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_description.assert_called_once_with("示例病")
        self.graph.find_diseases.assert_not_called()

    def test_description_question_handles_blank_record_and_database_error(self):
        self.graph.find_description.return_value = DiseaseDescription("示例病", " \n ")
        self.assertEqual(self.ask("什么是示例病？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_description.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("请介绍一下示例病。").status, "service_unavailable")

    def test_cause_question_uses_cause_field_in_combined_answer(self):
        self.graph.find_cause.return_value = DiseaseCause("示例病", "病因资料。")
        result = self.ask("示例病是怎么引起的？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(result.status, "ok")
        self.assertIn("示例病的知识库病因资料：\n病因资料。", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_cause.assert_called_once_with("示例病")
        self.graph.find_description.assert_not_called()

    def test_cause_question_handles_missing_record_and_database_failure(self):
        self.graph.find_cause.return_value = None
        self.assertEqual(self.ask("为什么会患上示例病？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_cause.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例病的发病原因有哪些？").status, "service_unavailable")

    def test_prevention_question_preserves_graph_excerpt_and_literature_sources(self):
        self.graph.find_prevention.return_value = DiseasePrevention("示例病", "  第一段。\n第二段。  ")
        result = self.ask("怎么预防示例病？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(result.status, "ok")
        self.assertIn("示例病的知识库预防资料：\n第一段。 第二段。", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_prevention.assert_called_once_with("示例病")
        self.graph.find_cause.assert_not_called()

    def test_prevention_question_handles_missing_record_and_database_error(self):
        self.graph.find_prevention.return_value = None
        self.assertEqual(self.ask("示例病有哪些预防措施？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_prevention.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例病一般如何预防？").status, "service_unavailable")

    def test_complications_use_graph_records_and_keep_literature_citations(self):
        self.graph.find_complications.return_value = DiseaseComplications("示例病", ("并发症甲", "并发症乙"))
        result = self.ask("示例病有哪些并发症？另外，查文献：这项研究用了什么方法？")
        self.assertEqual(result.status, "ok")
        self.assertIn("相关的并发症包括并发症甲、并发症乙", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_complications.assert_called_once_with("示例病")
        self.graph.find_symptoms.assert_not_called()

    def test_susceptible_groups_use_original_field_and_reject_placeholder(self):
        self.graph.find_susceptible_groups.side_effect = [
            DiseaseSusceptibility("示例病", "  示例人群。 "),
            DiseaseSusceptibility("示例病", "无特定人群 。"),
        ]
        result = self.ask("哪些人更容易患示例病？")
        self.assertEqual(result.status, "ok")
        self.assertIn("示例病的知识库易感人群资料：\n示例人群。", result.answer)
        self.assertEqual(self.ask("示例病的易感人群是哪些人？").status, "insufficient_information")
        self.graph.find_susceptible_groups.assert_called_with("示例病")

    def test_complication_and_susceptibility_queries_handle_database_failure(self):
        self.literature.search.return_value = []
        self.graph.find_complications.side_effect = HealthGraphLookupUnavailable
        self.graph.find_susceptible_groups.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例病可能会出现哪些并发症？").status, "service_unavailable")
        self.assertEqual(self.ask("示例病好发于哪些人群？").status, "service_unavailable")

    def test_treatment_questions_select_the_requested_record(self):
        self.graph.find_treatment.return_value = DiseaseTreatment(
            "示例病", ("方式甲", " 方式甲 ", "未知。", "方式乙"), "两周", "统计记录示例",
        )
        methods = self.ask("示例病的治疗方法有哪些？")
        duration = self.ask("示例病需要多长时间才能治好？")
        outcome = self.ask("示例病的治愈率是多少？")
        self.assertIn("治疗方式资料：\n方式甲、方式乙", methods.answer)
        self.assertIn("治疗周期资料：\n两周", duration.answer)
        self.assertIn("治愈相关资料：\n统计记录示例", outcome.answer)
        self.assertIn("不足以判断个人预后", outcome.answer)
        self.assertEqual([call.args for call in self.graph.find_treatment.call_args_list], [("示例病",)] * 3)

    def test_treatment_supports_combined_questions_and_missing_data(self):
        self.graph.find_treatment.return_value = DiseaseTreatment("示例病", (), "暂无资料", "资料记录")
        self.assertEqual(self.ask("如何治疗示例病？").status, "insufficient_information")
        self.assertEqual(self.ask("示例病通常需要治疗多久？").status, "insufficient_information")
        result = self.ask("示例病能治好吗？另外，查文献：这项研究用了什么方法？")
        self.assertIn("【知识图谱】\n示例病的知识库治愈相关资料", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.literature.search.return_value = []
        self.graph.find_treatment.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例病有哪些治疗方式？").status, "service_unavailable")

    def test_department_question_uses_graph_branch_in_combined_answer(self):
        self.graph.find_departments.return_value = DiseaseDepartments("示例病", ("示例科室",))
        result = self.ask("示例病挂什么科？另外，查文献：这项研究用了什么方法？")
        self.assertIn("相关的就诊科室包括示例科室", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.graph.find_departments.assert_called_once_with("示例病")

    def test_producer_question_routes_by_drug_name_and_handles_missing_data(self):
        self.graph.find_producers.return_value = DrugProducers("示例药品", ("示例药品", "示例厂商"))
        result = self.ask("药品：示例药品是哪个厂家生产的？")
        self.assertIn("生产厂商包括示例厂商", result.answer)
        self.graph.find_producers.assert_called_once_with("示例药品")
        self.graph.find_diseases_by_drug.assert_not_called()
        self.graph.find_producers.return_value = DrugProducers("示例药品", ("示例药品",))
        self.assertEqual(self.ask("示例药品是谁生产的？").status, "insufficient_information")
        self.graph.find_producers.return_value = None
        self.assertEqual(self.ask("示例药品是谁生产的？").status, "insufficient_information")
        self.literature.search.return_value = []
        self.graph.find_producers.side_effect = HealthGraphLookupUnavailable
        self.assertEqual(self.ask("示例药品的生产厂家是谁？").status, "service_unavailable")

    def test_producer_candidates_are_reported_as_source_abbreviations(self):
        self.graph.find_producers.return_value = DrugProducers("示例药品", (), ("示例制药",))
        result = self.ask("示例药品是哪个厂家生产的？")
        self.assertEqual(result.status, "ok")
        self.assertIn("厂商候选简称", result.answer)
        self.assertIn("示例制药", result.answer)
        self.assertIn("批准文号", result.answer)

    def test_greeting_does_not_call_graph_literature_or_model(self):
        result = self.ask("你好！")
        self.assertEqual(result.status, "ok")
        self.assertIn("你好", result.answer)
        self.assertEqual(self.graph.mock_calls, [])
        self.literature.search.assert_not_called()
        self.summarizer.summarize.assert_not_called()

    def test_specification_examples_resolve_the_expected_entity_and_query(self):
        self.graph.find_diseases.return_value = SymptomDiseases("咳嗽", ("示例病",))
        self.graph.find_drugs.return_value = DiseaseDrugs("感冒", ("示例药品",), 1)
        self.graph.find_diseases_by_drug.return_value = DrugDiseases("阿莫西林", ("示例病",), 1)
        self.graph.find_foods.return_value = DiseaseFoods("感冒", ("示例食品",), 0)

        for question, kind, name in (
            ("咳嗽可能是什么疾病？", "symptom", "咳嗽"),
            ("感冒常用什么药？", "disease", "感冒"),
            ("阿莫西林主要治疗什么疾病？", "drug", "阿莫西林"),
            ("感冒应该吃什么？", "disease", "感冒"),
        ):
            with self.subTest(question=question):
                self.assertEqual(graph_question_target(question), (kind, name))
                self.assertEqual(self.ask(question).status, "ok")

        self.graph.find_description.assert_not_called()
        self.graph.find_diseases.assert_called_once_with("咳嗽")
        self.graph.find_drugs.assert_called_once_with("感冒")
        self.graph.find_diseases_by_drug.assert_called_once_with("阿莫西林")
        self.graph.find_foods.assert_called_once_with("感冒", "suitable")

    def test_personal_diagnosis_and_prescription_requests_use_consultation_boundary(self):
        for question in ("我是不是得了高血压？", "请直接给我开处方", "我有高血压和糖尿病，应该吃什么药？"):
            result = self.ask(question)
            self.assertEqual(result.status, "consultation_boundary")
            self.assertIn("个人诊断和处方请由医生", result.answer)
        self.assertEqual(self.graph.mock_calls, [])
        self.literature.search.assert_not_called()

    def test_removed_static_topics_have_no_source_when_the_databases_return_none(self):
        self.literature.search.return_value = []
        self.graph.find_producers.return_value = None
        self.graph.find_diseases_by_drug.return_value = None
        for question in (
            "怎样养成规律的睡眠习惯？",
            "高原安牌维生素C颗粒有哪些成分？",
            "三黄片（国药准字H10940241）是哪个厂家生产的？",
            "阿莫西林主要治疗什么疾病？",
        ):
            with self.subTest(question=question):
                answer = self.ask(question)
                self.assertEqual(answer.status, "insufficient_information")
                self.assertFalse(answer.sources)
                self.assertNotEqual(answer.origin, "reference")

    def test_bare_entity_dispatches_by_graph_entity_type(self):
        self.graph.find_entity_kind.side_effect = ["disease", "symptom", None]
        self.graph.find_description.return_value = DiseaseDescription("示例病", "简介内容。")
        self.graph.find_diseases.return_value = SymptomDiseases("示例症状", ("示例病",))
        self.assertIn("示例病的知识库简介", self.ask("示例病？").answer)
        self.assertIn("与示例症状相关的疾病包括示例病", self.ask("示例症状").answer)
        self.assertEqual(self.ask("不存在条目").status, "insufficient_information")
        self.graph.find_description.assert_called_once_with("示例病")
        self.graph.find_diseases.assert_called_once_with("示例症状")
        self.literature.search.assert_not_called()

    def test_open_health_question_searches_without_an_explicit_prefix(self):
        question = "最近总感觉身体不舒服，应该注意什么？"
        result = self.ask(question)
        self.assertEqual(result.sources, self.sources)
        self.literature.search.assert_called_once_with(question)
        self.summarizer.summarize.assert_called_once_with(question, self.sources)
        self.assertEqual(self.graph.mock_calls, [])

    def test_open_health_subquestion_can_join_fixed_graph_question(self):
        open_question = "最近睡不好，应该注意什么？"
        result = self.ask("示例病有哪些症状？另外，" + open_question)
        self.assertIn("【知识图谱】", result.answer)
        self.assertIn("【文献】", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.literature.search.assert_called_once_with(open_question)

    def test_dependent_search_uses_only_candidates_returned_by_the_graph(self):
        symptom = "示例症状"
        diseases = ("甲病", "乙病", "丙病", "丁病")
        step_order = []

        def graph_lookup(name):
            self.assertEqual(name, symptom)
            step_order.append("graph")
            return SymptomDiseases(symptom, diseases)

        def search(query):
            self.assertEqual(step_order, ["graph"])
            self.assertIn("候选疾病：甲病、乙病、丙病", query)
            self.assertNotIn("丁病", query)
            self.assertIn("睡眠质量", query)
            step_order.append("literature")
            return self.sources

        self.graph.find_diseases.side_effect = graph_lookup
        self.literature.search.side_effect = search
        result = self.ask("先查示例症状对应哪些疾病？再查这些疾病与睡眠质量有关的研究。")
        self.assertEqual(step_order, ["graph", "literature"])
        self.assertEqual(result.status, "ok")
        self.assertIn("用于检索的候选疾病：甲病、乙病、丙病", result.answer)
        self.assertEqual(result.sources, self.sources)

    def test_no_candidates_or_graph_failure_stops_dependent_search(self):
        question = "先查示例症状对应哪些疾病？再查这些疾病的研究。"
        self.graph.find_diseases.return_value = None
        self.assertEqual(self.ask(question).status, "insufficient_information")
        self.graph.find_diseases.side_effect = HealthGraphLookupUnavailable
        result = self.ask(question)
        self.assertEqual(result.status, "service_unavailable")
        self.assertIn("缺少候选疾病", result.answer)
        self.literature.search.assert_not_called()

    def test_single_graph_query_falls_back_to_literature(self):
        question = "示例病有哪些症状？"
        self.graph.find_symptoms.side_effect = HealthGraphLookupUnavailable
        result = self.ask(question)
        self.assertEqual(result.status, "ok")
        self.assertIn("健康知识库暂时无法访问", result.answer)
        self.assertEqual(result.sources, self.sources)
        self.literature.search.assert_called_once_with(question)

    def test_failed_literature_query_can_fall_back_to_fixed_graph_lookup(self):
        self.literature.search.side_effect = LiteratureSearchUnavailable
        result = self.ask("查文献：示例病有哪些症状？")
        self.assertEqual(result.status, "ok")
        self.assertIn("关联的症状包括示例症状", result.answer)
        self.assertIn("文献检索暂时不可用", result.answer)
        self.graph.find_symptoms.assert_called_once_with("示例病")

    def test_dependent_search_keeps_graph_and_raw_sources_when_model_fails(self):
        self.graph.find_diseases.return_value = SymptomDiseases("示例症状", ("示例病",))
        self.summarizer.summarize.side_effect = LiteratureSummaryUnavailable
        result = self.ask("先查示例症状对应哪些疾病？再查这些疾病的研究。")
        self.assertEqual(result.status, "ok")
        self.assertIn("摘要暂不可用", result.answer)
        self.assertIn("用于检索的候选疾病：示例病", result.answer)
        self.assertEqual(result.sources, self.sources)
