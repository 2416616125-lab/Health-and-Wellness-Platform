import json
import logging
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from unittest.mock import Mock, patch
from urllib.parse import quote
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from health_qa import main
from health_qa.application.agents.consultation_agent import build_consultation_agent
from health_qa.application.agents.consultation_tools import consultation_tools
from health_qa.application.agents.qa_workflow import build_qa_workflow
from health_qa.application.answers import ConfirmationOption, ConfirmationPrompt, GraphEvidence, QuestionAnswer
from health_qa.application.internal_access import LOGIN_ATTEMPTS, SESSION_SECONDS, InternalAccess, LoginRateLimited
from health_qa.config import Settings
from health_qa.domain.access import Role
from health_qa.domain.graph_management import GraphEditConflict
from health_qa.domain.health_graph import DrugDiseases, DrugProducers, HealthGraphLookupUnavailable, SymptomDiseases
from health_qa.domain.literature import Passage
from health_qa.infrastructure.document_catalog import SQLiteDocumentCatalog
from health_qa.infrastructure.internal_accounts import InternalAccountStore
from health_qa.infrastructure.retrieval.lexical import SQLiteLiteratureSearch
from health_qa.interfaces.consult.visitor import VISITOR_COOKIE, visitor_owner
from health_qa.interfaces.workbench import COOKIE_NAME
from tests.support.memory import MemoryStore


class WorkbenchTest(unittest.TestCase):
    password = "workbench internal test"

    @classmethod
    def setUpClass(cls):
        folder = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.account_path = Path(folder) / "accounts.sqlite3"
        store = InternalAccountStore(cls.account_path)
        for username, role in (("ops", Role.ADMINISTRATOR), ("support", Role.MAINTAINER)):
            store.add(username, cls.password, role)
        with closing(sqlite3.connect(cls.account_path)) as connection, connection:
            connection.execute("""INSERT INTO internal_accounts
                                SELECT 'retired', 'consultant', salt, password_hash FROM internal_accounts WHERE username='ops'""")

    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.catalog_path = folder / "catalog.sqlite3"
        self.documents_path = folder / "files"
        self.documents_path.mkdir()
        settings = Settings(_env_file=None, internal_accounts_path=self.account_path, neo4j_password="",
                            deepseek_api_key="", qa_agent_enabled=False, document_catalog_path=self.catalog_path,
                            literature_documents_path=self.documents_path, faq_database_path=folder / "faq.sqlite3",
                            consultation_database_path=folder / "consultations.sqlite3",
                            literature_lexical_path=folder / "lexical.sqlite3")
        self.enterContext(patch.object(main, "Settings", return_value=settings))
        self.enterContext(patch.object(main, "RedisConsultationMemoryStore", return_value=MemoryStore()))
        self.client = self.enterContext(TestClient(main.app, follow_redirects=False))
        self.visitors = {}

    def sign_in(self, username):
        return self.client.post("/auth/login", json={"username": username, "password": self.password})

    def visit(self, name="first"):
        self.client.cookies.delete(COOKIE_NAME)
        self.client.cookies.delete(VISITOR_COOKIE)
        if name in self.visitors:
            self.client.cookies.set(VISITOR_COOKIE, self.visitors[name])
        self.assertEqual(self.client.get("/").status_code, 200)
        token = self.client.cookies[VISITOR_COOKIE]
        self.visitors[name] = token
        return visitor_owner(token)

    def test_public_consultation_and_protected_workbenches(self):
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn('href="/login">后台登录</a>', home.text)
        self.assertEqual(home.headers["cache-control"], "no-store")
        visitor = self.client.cookies[VISITOR_COOKIE]
        self.assertIn("httponly", home.headers["set-cookie"].lower())
        self.assertIn("samesite=lax", home.headers["set-cookie"].lower())
        self.assertEqual(self.client.get("/consult").status_code, 200)
        self.assertEqual(self.client.cookies[VISITOR_COOKIE], visitor)
        self.assertNotIn(COOKIE_NAME, self.client.cookies)
        for path in ("/admin", "/maintenance"):
            response = self.client.get(path)
            self.assertEqual((response.status_code, response.headers["location"]), (303, "/login"))
        self.assertEqual(self.client.get("/login").status_code, 200)
        self.assertEqual(self.client.get("/auth/demo-accounts").status_code, 404)
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/health/dependencies").status_code, 401)
        self.assertEqual(self.client.post("/api/v1/qa", json={"question": "你好"}).status_code, 200)
        self.assertEqual(self.client.post("/api/v1/qa/stream", json={"question": "你好"}).status_code, 200)

    def test_retired_consultation_accounts_are_removed_without_exposing_saved_history(self):
        with closing(sqlite3.connect(self.account_path)) as connection:
            roles = {row[0] for row in connection.execute("SELECT role FROM internal_accounts")}
        self.assertEqual(roles, {"administrator", "maintainer"})
        self.assertEqual(self.sign_in("retired").status_code, 401)
        store = self.client.app.state.consultation_history.store
        old = store.create("retired")
        self.visit()
        self.assertEqual(self.client.get("/api/v1/consult/sessions").json(), [])
        self.assertEqual(self.client.get(f"/api/v1/consult/sessions/{old.id}").status_code, 404)
        self.assertEqual(store.list("retired"), (old,))

    def test_each_role_has_a_separate_home_and_api_permissions(self):
        routes = ("/admin", "/maintenance")
        for username, home in zip(("ops", "support"), routes, strict=True):
            with self.subTest(username=username):
                login = self.sign_in(username)
                self.assertEqual(login.json(), {"redirect": home})
                attributes = login.headers["set-cookie"].lower()
                self.assertIn("httponly", attributes)
                self.assertIn("samesite=strict", attributes)
                self.assertEqual(self.client.get("/login").headers["location"], home)
                self.assertEqual(self.client.get("/").status_code, 200)
                for route in routes:
                    response = self.client.get(route)
                    self.assertEqual(response.status_code, 200 if route == home else 403)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                status = self.client.get("/health/dependencies")
                self.assertEqual(status.status_code, 200 if home == "/maintenance" else 403)

    def test_logout_revokes_the_cookie_and_cross_origin_write_is_rejected(self):
        self.assertEqual(self.sign_in("support").status_code, 200)
        token = self.client.cookies.get(COOKIE_NAME)
        untrusted = {"Origin": "https://untrusted.invalid"}
        self.assertEqual(self.client.post("/auth/logout", headers=untrusted).status_code, 403)
        self.assertEqual(self.client.post("/api/v1/qa", json={"question": "你好"}, headers=untrusted).status_code, 403)
        self.assertEqual(self.client.post("/auth/logout").headers["location"], "/")
        self.client.cookies.set(COOKIE_NAME, token)
        self.assertEqual(self.client.get("/health/dependencies").status_code, 401)

    def test_same_conversation_id_is_scoped_to_the_browser_visitor(self):
        payload = {"question": "测试会话", "session_id": str(uuid4())}
        with patch("health_qa.interfaces.api.qa._ask_legacy", return_value=QuestionAnswer("ok", "测试回复")) as ask:
            for visitor in ("first", "first", "other"):
                self.visit(visitor)
                self.assertEqual(self.client.post("/api/v1/qa", json=payload).status_code, 200)
        first, repeat, other = (call.args[0].session_id for call in ask.call_args_list)
        self.assertEqual(first, repeat)
        self.assertNotEqual(first, other)

    def test_streamed_api_can_start_without_a_visitor_cookie(self):
        payload = {"question": "测试会话", "session_id": str(uuid4())}
        with patch("health_qa.interfaces.api.qa._ask_legacy", return_value=QuestionAnswer("ok", "测试回复")) as ask:
            self.assertEqual(self.client.post("/api/v1/qa/stream", json=payload).status_code, 200)
            self.assertIn(VISITOR_COOKIE, self.client.cookies)
            self.assertEqual(self.client.post("/api/v1/qa", json=payload).status_code, 200)
        self.assertEqual(ask.call_args_list[0].args[0].session_id, ask.call_args_list[1].args[0].session_id)

    def test_answer_feedback_uses_saved_turn_and_is_visible_only_to_maintenance(self):
        self.visit()
        base = "/api/v1/consult/sessions"
        session = self.client.post(base).json()["id"]
        with patch("health_qa.interfaces.api.consultations.answer_legacy",
                   return_value=(QuestionAnswer("ok", "原始答复"), None)):
            streamed = self.client.post(f"{base}/{session}/stream", json={"question": "问甲"})
        done = json.loads(streamed.text.splitlines()[-1])
        turn = self.client.get(f"{base}/{session}").json()[0]
        self.assertTrue(done["created_at"])
        self.assertEqual(turn["created_at"], done["created_at"])
        url = f"{base}/{session}/turns/{turn['turn_id']}/feedback"
        inbox = "/api/v1/maintenance/answer-feedback"
        self.assertEqual(self.client.post(url, json={"comment": "留言", "answer": "替换答复"}).status_code, 422)
        self.assertEqual(self.client.post(url, json={"comment": "  留言  "}).status_code, 204)
        self.assertEqual(self.client.post(url, json={"comment": "留言"}).status_code, 204)
        self.assertEqual(self.client.get(inbox).status_code, 401)
        self.visit("other")
        self.assertEqual(self.client.post(url, json={}).status_code, 404)
        self.visit()
        second = self.client.post(base).json()["id"]
        self.assertEqual(self.client.post(url.replace(session, second), json={}).status_code, 404)
        self.assertEqual(self.client.post(url, json={}).status_code, 204)
        self.client.delete(f"{base}/{session}")
        self.sign_in("support")
        reports = self.client.get(inbox).json()
        self.assertEqual([(r["question"], r["answer"], r["reporter"], r["comment"]) for r in reports], [
            ("问甲", "原始答复", "访客", ""), ("问甲", "原始答复", "访客", "留言"),
        ])
        self.assertEqual(self.client.get(inbox, params={"before": reports[0]["id"]}).json(), reports[1:])

    def test_saved_dizziness_stream_uses_only_the_graph(self):
        self.visit()
        base = "/api/v1/consult/sessions"
        questions = ("我头晕，可能是什么病？", "我头晕，怎么回事？")
        graph = Mock()
        diseases = (*(f"关联疾病{i:03}" for i in range(289)), "耳石症", "贫血")
        graph.find_diseases.return_value = SymptomDiseases("头晕", diseases)
        main.app.state.graph_lookup = graph
        main.app.state.qa_workflow = build_qa_workflow(graph, Mock())
        for agent_enabled in (True, False):
            with self.subTest(agent_enabled=agent_enabled), patch.object(main.app.state, "qa_agent_enabled", agent_enabled):
                session = self.client.post(base).json()["id"]
                for question in questions:
                    response = self.client.post(f"{base}/{session}/stream", json={"question": question})
                    self.assertEqual(response.status_code, 200)
                    events = [json.loads(line) for line in response.text.splitlines()]
                    done = events[-1]
                    self.assertEqual((done["event"], done["status"], done.get("origin")), ("done", "ok", "graph"))
                    self.assertEqual(done["graph_sources"][0]["entity"], "头晕")
                    self.assertEqual(done["graph_sources"][0]["total"], len(diseases))
                    self.assertEqual(done["graph_sources"][0]["values"], list(diseases))
                    self.assertNotIn("sources", done)
                    answer = "".join(event["text"] for event in events if event["event"] == "delta")
                    for disease in diseases[:4]:
                        self.assertIn(disease, answer)
                    self.assertNotIn("耳石症", answer)
                    self.assertIn("[G1]", answer)
                saved = self.client.get(f"{base}/{session}").json()
                self.assertEqual([turn["question"] for turn in saved], list(questions))
                self.assertTrue(all(turn["origin"] == "graph" for turn in saved))
                self.assertTrue(all(turn["graph_sources"][0]["values"] == list(diseases) for turn in saved))

    def test_saved_consultation_exposes_soft_routing_in_a_redacted_trace(self):
        self.visit()
        state = self.client.app.state
        state.qa_agent_enabled = True
        graph = Mock()
        graph.find_entity_types.return_value = ("Symptom",)
        graph.find_diseases.return_value = SymptomDiseases("头晕", ("示例证据疾病",))
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "id": "model-call-private-id", "name": "lookup_symptom_diseases", "args": {"symptom": "头晕"},
            }]),
            AIMessage(content=json.dumps({"kind": "answer", "points": [
                {"text": "可核对示例证据疾病。", "citations": ["G1"]},
            ]}, ensure_ascii=False)),
        ]
        routing = Mock(return_value='{"intent":"other"}')
        review = Mock(return_value=json.dumps({"supported": [{"point": 1, "quotes": [
            {"citation": "G1", "quote": "示例证据疾病"},
        ]}]}))
        state.consultation_agent = build_consultation_agent(
            model, consultation_tools(graph, Mock()), review, retrieval_routing=routing,
        )
        base = "/api/v1/consult/sessions"
        session = self.client.post(base).json()["id"]
        question = "这两天老是头晕，怎么回事？"
        reply = self.client.post(f"{base}/{session}/stream", json={"question": question})
        done = json.loads(reply.text.splitlines()[-1])
        self.assertEqual((done["status"], done["origin"]), ("ok", "graph"))
        graph.find_entity_types.assert_not_called()
        graph.find_diseases.assert_called_once_with("头晕")
        routing.assert_called_once()
        logs_url = "/api/v1/maintenance/logs"
        self.assertEqual(self.client.get(logs_url).status_code, 401)
        self.assertEqual(self.sign_in("support").status_code, 200)
        logs = self.client.get(logs_url)
        trace, = [entry for entry in logs.json() if entry["module"] == "consultation_trace"]
        self.assertEqual(trace["level"], "INFO")
        for stage in (
            "route decision=semantic_intent",
            "retrieval tool=lookup_symptom_diseases operation=none status=ok", "review supported=1 proposed=1",
            "result status=ok origin=graph",
        ):
            self.assertIn(stage, trace["message"])
        for private in (question, "头晕", "示例证据疾病", "model-call-private-id", self.client.cookies[VISITOR_COOKIE], session):
            self.assertNotIn(private, trace["message"])

    def test_saved_consultation_rewrites_unmatched_symptoms_after_invalid_route(self):
        self.visit()
        state = self.client.app.state
        state.qa_agent_enabled = True
        question = "用户感觉头有点晕，胸闷，食欲不好，可能是什么病？"
        graph = Mock()
        associations = {
            "头晕": SymptomDiseases("头晕", ("共同候选", "单项候选甲")),
            "胸闷": SymptomDiseases("胸闷", ("共同候选", "单项候选乙")),
            "食欲不振": SymptomDiseases("食欲不振", ("共同候选",)),
        }
        graph.find_diseases_for_symptoms.side_effect = lambda names: {
            name: associations[name] for name in names if name in associations
        }
        router = Mock(side_effect=[
            '{}',
            json.dumps({"symptoms": [
                {"mention": "头有点晕", "query": "头晕"},
                {"mention": "胸闷", "query": "不应再次查询"},
                {"mention": "食欲不好", "query": "胃口不好"},
            ]}, ensure_ascii=False),
            json.dumps({"symptoms": [
                {"mention": "食欲不好", "query": "食欲不振", "alternatives": ["食欲减退"]},
            ]}, ensure_ascii=False),
        ])
        model = Mock()
        state.consultation_agent = build_consultation_agent(
            model, consultation_tools(graph, Mock()), retrieval_routing=router, graph_lookup=graph,
        )
        base = "/api/v1/consult/sessions"
        session = self.client.post(base).json()["id"]
        reply = self.client.post(f"{base}/{session}/stream", json={"question": question})
        events = [json.loads(line) for line in reply.text.splitlines()]
        terminal = events[-1]
        self.assertEqual((terminal["status"], terminal["origin"]), ("ok", "graph"))
        self.assertEqual([source["entity"] for source in terminal["graph_sources"][:3]], ["头晕", "胸闷", "食欲不振"])
        self.assertEqual(terminal["graph_sources"][-1]["values"], ["共同候选"])
        answer = "".join(event["text"] for event in events if event["event"] == "delta")
        self.assertIn("共同候选", answer)
        self.assertNotIn("单项候选", answer)
        self.assertEqual(json.loads(router.call_args_list[1].args[1])["unmatched"], {
            "头有点晕": ["头有点晕"], "食欲不好": ["食欲不好"],
        })
        self.assertEqual(json.loads(router.call_args.args[1])["unmatched"], {
            "食欲不好": ["食欲不好", "胃口不好"],
        })
        self.assertEqual(router.call_count, 3)
        self.assertEqual([call.args[0] for call in graph.find_diseases_for_symptoms.call_args_list], [
            ("头有点晕", "胸闷", "食欲不好"), ("头晕", "胃口不好"), ("食欲不振", "食欲减退"),
        ])
        self.assertEqual(self.client.get(f"{base}/{session}").json()[0]["answer"], answer)
        model.bind_tools.assert_not_called()

    def test_saved_consultation_adds_symptoms_to_the_previous_graph_filter(self):
        self.visit()
        state = self.client.app.state
        state.qa_agent_enabled = True
        associations = {
            "腹痛": SymptomDiseases("腹痛", ("仅腹痛疾病", "双项共同疾病", "三项共同疾病")),
            "头晕": SymptomDiseases("头晕", ("仅头晕疾病", "双项共同疾病", "三项共同疾病")),
            "胸闷": SymptomDiseases("胸闷", ("仅胸闷疾病", "三项共同疾病")),
        }
        graph = Mock()
        graph.find_diseases.side_effect = associations.get
        graph.find_diseases_for_symptoms.side_effect = lambda names: {
            name: associations[name] for name in names if name in associations
        }
        model = Mock()
        model.bind_tools.return_value.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{
                "id": "first", "name": "lookup_symptom_diseases", "args": {"symptom": "腹痛"},
            }]),
            AIMessage(content='{"kind":"answer","points":[{"text":"可核对腹痛的图谱关联。","citations":["G1"]}]}'),
            AIMessage(content="", tool_calls=[{
                "id": "old-second", "name": "lookup_symptom_diseases", "args": {"symptom": "头晕"},
            }]),
            AIMessage(content='{"kind":"answer","points":[{"text":"可核对头晕的图谱关联。","citations":["G1"]}]}'),
        ]
        state.graph_lookup = graph
        state.consultation_agent = build_consultation_agent(
            model, consultation_tools(graph, Mock()), retrieval_routing=Mock(return_value='{"sources":["graph"]}'),
            graph_lookup=graph,
        )
        base = "/api/v1/consult/sessions"
        session = self.client.post(base).json()["id"]

        def ask(question, id_=session):
            response = self.client.post(f"{base}/{id_}/stream", json={"question": question})
            events = [json.loads(line) for line in response.text.splitlines()]
            return events[-1], "".join(event["text"] for event in events if event["event"] == "delta")

        first, _ = ask("哪些疾病的症状是腹痛？")
        self.assertEqual(first["graph_sources"][0]["entity"], "腹痛")
        second, answer = ask("如果还头晕呢？")
        self.assertEqual(second["graph_sources"][-1]["relation"], "symptom_intersection")
        self.assertEqual(second["graph_sources"][-1]["values"], ["双项共同疾病", "三项共同疾病"])
        self.assertNotIn("仅头晕疾病", answer)
        self.assertNotIn("仅腹痛疾病", answer)
        # Recreate the application object while retaining the shared memory store.
        state.consultation_history = type(state.consultation_history)(
            state.consultation_history.store, state.consultation_memory,
        )
        third, _ = ask("再加上胸闷呢？")
        self.assertEqual(third["graph_sources"][-1]["values"], ["三项共同疾病"])
        other = self.client.post(base).json()["id"]
        follow_up, _ = ask("如果还头晕呢？", other)
        self.assertEqual(follow_up["status"], "clarification_required")
        self.assertNotIn("graph_sources", follow_up)

    def test_personal_medication_question_returns_a_boundary_before_retrieval_in_saved_chat(self):
        owner = self.visit()
        state = self.client.app.state
        state.qa_agent_enabled = True
        graph, literature, model, route = Mock(), Mock(), Mock(), Mock()
        state.graph_lookup = graph
        agent = build_consultation_agent(
            model, consultation_tools(graph, literature), retrieval_routing=route, graph_lookup=graph,
        )
        base = "/api/v1/consult/sessions"
        session = self.client.post(base).json()["id"]
        question = "我有高血压和糖尿病，应该吃什么药？"
        legacy = QuestionAnswer(
            "insufficient_information", "咨询助手提供一般健康资料。个人诊断和处方请由医生结合实际情况评估。",
        )
        store = state.consultation_history.store
        store.append(owner, UUID(session), question, legacy)
        for workflow in (agent, None):
            with self.subTest(model_configured=workflow is not None):
                state.consultation_agent = workflow
                response = self.client.post(f"{base}/{session}/stream", json={
                    "question": question,
                })
                events = [json.loads(line) for line in response.text.splitlines()]
                self.assertEqual(response.status_code, 200)
                done = events[-1]
                self.assertEqual(done["status"], "consultation_boundary")
                self.assertNotIn("graph_sources", done)
                self.assertNotIn("sources", done)
                self.assertEqual([event["stage"] for event in events if event["event"] == "stage"], ["accepted"])
        self.assertEqual([turn["status"] for turn in self.client.get(f"{base}/{session}").json()],
                         ["consultation_boundary"] * 3)
        self.assertEqual(store.turns(owner, UUID(session))[0].answer, legacy)
        route.assert_not_called()
        model.bind_tools.assert_not_called()
        self.assertEqual(graph.mock_calls, [])
        self.assertEqual(literature.mock_calls, [])

    def test_saved_answer_omits_old_boilerplate_and_retains_evidence(self):
        owner = self.visit()
        store = self.client.app.state.consultation_history.store
        session = store.create(owner)
        statement = "图谱记录包含已核对的症状。[G1]"
        dependency_notice = "部分查询服务暂不可用，以上根据当前可用资料整理。"
        old_answer = "\n".join((statement, "图谱内容反映知识库记录，个人判断请由专业人员评估。",
                                dependency_notice, "部分内容因依据不足未列出。"))
        evidence = GraphEvidence("G1", "测试疾病", "has_symptom", ("测试症状",))
        store.append(owner, session.id, "测试咨询", QuestionAnswer(
            "ok", old_answer, origin="graph", graph_sources=[evidence],
        ))
        saved = self.client.get(f"/api/v1/consult/sessions/{session.id}").json()[0]
        self.assertEqual(saved["answer"], f"{statement}\n{dependency_notice}")
        self.assertEqual(saved["graph_sources"][0]["id"], "G1")
        self.assertEqual(store.turns(owner, session.id)[0].answer.answer, old_answer)

    def test_saved_conversation_and_selection_stay_with_the_visitor_and_original_question(self):
        url = "/api/v1/consult/sessions"
        self.assertEqual(self.client.get(url).json(), [])
        self.visit()
        first = self.client.post(url).json()["id"]
        second = self.client.post(url).json()["id"]
        question = "黄连的成分"
        prompt = ConfirmationPrompt("选择查询对象", (
            ConfirmationOption("黄连上清丸", "drug"),
            ConfirmationOption("复方黄连素片", "drug", "示例编号"),
        ))
        clarification = QuestionAnswer("clarification_required", "待确认产品", confirmation=prompt)
        self.client.app.state.qa_agent_enabled = True
        with patch("health_qa.interfaces.api.consultations.answer_with_context",
                   side_effect=[clarification, QuestionAnswer("service_unavailable", "模型连接失败"),
                                QuestionAnswer("ok", "确认后的答复")]) as generate:
            first_response = self.client.post(f"{url}/{first}/stream", json={"question": question})
            first_turn = json.loads(first_response.text.splitlines()[-1])
            self.assertEqual(first_turn["confirmation"]["options"][1]["name"], "复方黄连素片")
            self.assertEqual(self.client.get(f"{url}/{second}").json(), [])
            self.visit("other")
            self.assertEqual(self.client.get(url).json(), [])
            self.assertEqual(self.client.get(f"{url}/{first}").status_code, 404)
            self.assertEqual(self.client.delete(f"{url}/{first}").status_code, 404)
            self.assertEqual(self.client.post(f"{url}/{first}/stream", json={"question": "你好"}).status_code, 404)
            self.visit()
            self.assertEqual({item["id"] for item in self.client.get(url).json()}, {first, second})
            restored = self.client.get(f"{url}/{first}").json()
            self.assertEqual(restored[0]["question"], question)
            self.assertEqual(restored[0]["confirmation"], first_turn["confirmation"])
            invalid = self.client.post(f"{url}/{first}/stream", json={"turn_id": first_turn["turn_id"], "option": 2})
            self.assertEqual(invalid.status_code, 409)
            selection = {"turn_id": first_turn["turn_id"], "option": 1}
            failed = self.client.post(f"{url}/{first}/stream", json=selection)
            self.assertEqual(json.loads(failed.text.splitlines()[-1])["status"], "service_unavailable")
            self.assertEqual(self.client.get(f"{url}/{first}").json()[-1]["status"], "service_unavailable")
            picked = self.client.post(f"{url}/{first}/stream", json=selection)
            self.assertEqual(json.loads(picked.text.splitlines()[-1])["status"], "ok")
            self.assertIn("复方黄连素片（示例编号）", generate.call_args.args[1])
            self.assertIn(question, generate.call_args.args[1])
            self.assertEqual(generate.call_args.args[2].recent[-1].question, question)
            self.assertEqual(self.client.get(f"{url}/{first}").json()[-1]["question"], "复方黄连素片（示例编号）")
            self.assertEqual(self.client.post(f"{url}/{first}/stream", json=selection).status_code, 409)
        self.assertEqual(self.client.delete(f"{url}/{first}").status_code, 204)
        self.assertEqual(self.client.get(f"{url}/{first}").status_code, 404)
        self.assertEqual([item["id"] for item in self.client.get(url).json()], [second])

    def test_confirmed_product_does_not_supply_static_evidence_after_model_failure(self):
        self.visit()
        self.client.app.state.qa_agent_enabled = True
        base = "/api/v1/consult/sessions"
        session = self.client.post(base).json()["id"]
        url = f"{base}/{session}/stream"
        prompt = ConfirmationPrompt("选择查询对象", (ConfirmationOption("黄连上清丸", "drug"),), "effect")
        with patch("health_qa.interfaces.api.consultations.answer_with_context", side_effect=[
            QuestionAnswer("clarification_required", "待确认产品", confirmation=prompt),
            QuestionAnswer("service_unavailable", "模型连接失败"),
        ]):
            initial = self.client.post(url, json={"question": "黄连有什么功效？"})
            choice = json.loads(initial.text.splitlines()[-1])
            result = self.client.post(url, json={"turn_id": choice["turn_id"], "option": 0})
        done = json.loads(result.text.splitlines()[-1])
        self.assertEqual(done["status"], "service_unavailable")
        self.assertNotIn("sources", done)

    def test_confirmed_drug_queries_both_original_fields(self):
        self.visit()
        state = self.client.app.state
        state.qa_agent_enabled = True
        graph = Mock()
        name = "示例片"
        graph.list_drug_names.return_value = (name, "示例胶囊")
        diseases = tuple(f"示例病{i:02}" for i in range(38))
        graph.find_diseases_by_drug.return_value = DrugDiseases(name, diseases, len(diseases))
        model = Mock()
        question = "示例涉及哪些疾病，又是哪家企业负责生产的？"
        route = Mock(return_value=json.dumps({
            "shared_product": {"name": "示例"},
            "steps": [
                {"id": 1, "question": "示例涉及哪些疾病", "graph_operation": "diseases_for_drug"},
                {"id": 2, "question": "又是哪家企业负责生产的", "graph_operation": "producers"},
            ],
        }, ensure_ascii=False))
        state.consultation_agent = build_consultation_agent(
            model, consultation_tools(graph, Mock()), retrieval_routing=route, graph_lookup=graph,
        )
        model.reset_mock()
        base = "/api/v1/consult/sessions"
        for producer in (DrugProducers(name, (), ("示例厂商",)), None, HealthGraphLookupUnavailable()):
            with self.subTest(producer=producer):
                graph.reset_mock()
                route.reset_mock()
                graph.find_producers.side_effect = [producer]
                session = self.client.post(base).json()["id"]
                url = f"{base}/{session}/stream"
                initial = self.client.post(url, json={"question": question})
                turn = json.loads(initial.text.splitlines()[-1])
                self.assertEqual(turn["status"], "clarification_required")
                self.assertNotIn("continuation_plan", turn)
                graph.find_diseases_by_drug.assert_not_called()
                graph.find_producers.assert_not_called()
                option = next(index for index, item in enumerate(turn["confirmation"]["options"]) if item["name"] == name)
                result = self.client.post(url, json={"turn_id": turn["turn_id"], "option": option})
                saved = self.client.get(f"{base}/{session}").json()[-1]
                graph.find_diseases_by_drug.assert_called_once_with(name)
                graph.find_producers.assert_called_once_with(name)
                graph.list_drug_names.assert_called_once()
                route.assert_called_once()
                model.assert_not_called()
                events = [json.loads(line) for line in result.text.splitlines()]
                streamed = "".join(event["text"] for event in events if event["event"] == "delta")
                self.assertEqual(saved["answer"], streamed)
                self.assertEqual(saved["status"], events[-1]["status"])
                self.assertEqual(saved["graph_sources"][0]["values"], list(diseases))
                self.assertIn("具体适应证", saved["answer"])
                if isinstance(producer, DrugProducers):
                    self.assertEqual(saved["status"], "ok")
                    self.assertIn("厂商候选简称", saved["answer"])
                    self.assertEqual(saved["graph_sources"][1]["producer_status"], "candidate")
                    self.assertEqual(saved["graph_sources"][1]["values"], ["示例厂商"])
                else:
                    self.assertEqual(saved["status"], "insufficient_information")
                    self.assertIn("生产厂商资料", saved["answer"])
                    self.assertEqual(len(saved["graph_sources"]), 1)

    def test_custom_title_is_saved_and_can_only_be_changed_by_the_owner(self):
        base = "/api/v1/consult/sessions"
        self.visit()
        session_id = self.client.post(base).json()["id"]
        url = f"{base}/{session_id}"
        self.assertEqual(self.client.post(f"{url}/stream", json={"question": "你好"}).status_code, 200)
        original = self.client.get(base).json()[0]
        self.assertEqual(original["title"], "你好")
        self.assertEqual(self.client.patch(url, json={"custom_title": "字" * 49}).status_code, 422)
        self.assertEqual(
            self.client.patch(url, json={"custom_title": "外站"}, headers={"Origin": "https://untrusted.invalid"}).status_code,
            403,
        )
        renamed = self.client.patch(url, json={"custom_title": "  睡眠咨询  "})
        self.assertEqual(renamed.status_code, 200)
        self.assertEqual(renamed.headers["cache-control"], "no-store")
        self.assertEqual(renamed.json(), {**original, "title": "睡眠咨询", "custom_title": "睡眠咨询"})
        self.client.cookies.delete(VISITOR_COOKIE)
        self.assertEqual(self.client.patch(url, json={"custom_title": "没有访客标识"}).status_code, 404)
        self.visit("other")
        self.assertEqual(self.client.patch(url, json={"custom_title": "其他账号"}).status_code, 404)
        self.visit()
        self.assertEqual(self.client.get(base).json()[0]["title"], "睡眠咨询")
        self.assertEqual(self.client.get(url).json()[0]["question"], "你好")
        reset = self.client.patch(url, json={"custom_title": "  "})
        self.assertEqual(reset.json(), original)

    def test_bad_login_avoids_echoing_credentials_and_https_sets_secure_cookie(self):
        response = self.client.post("/auth/login", json={"username": "ops", "password": "incorrect password"})
        self.assertEqual(response.status_code, 401)
        self.assertNotIn("incorrect password", response.text)
        response = self.client.post("/auth/login", json={"username": "ops", "password": ["redact me"]})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("redact me", response.text)
        response = self.client.post("https://testserver/auth/login",
                                    json={"username": "ops", "password": self.password})
        self.assertIn("secure", response.headers["set-cookie"].lower())

    def test_login_attempts_are_rate_limited(self):
        authenticate = Mock(return_value=None)
        access = InternalAccess(authenticate)
        for _ in range(LOGIN_ATTEMPTS):
            self.assertIsNone(access.sign_in("unknown", "test", "local", ""))
        with self.assertRaises(LoginRateLimited):
            access.sign_in("unknown", "test", "local", "")
        self.assertEqual(authenticate.call_count, LOGIN_ATTEMPTS)

    def test_expired_session_requires_login_again(self):
        with patch("health_qa.application.internal_access.monotonic", return_value=0) as clock:
            login = self.sign_in("ops")
            self.assertEqual(login.status_code, 200)
            clock.return_value = SESSION_SECONDS
            self.assertEqual(self.client.get("/health/dependencies").status_code, 401)
            self.assertEqual(self.client.get("/admin").headers["location"], "/login")

    def test_graph_management_is_reserved_for_the_administrator(self):
        path = "/api/v1/admin/graph"
        self.assertEqual(self.client.get(f"{path}/schema").status_code, 401)
        self.assertEqual(self.sign_in("support").status_code, 200)
        self.assertEqual(self.client.get(f"{path}/schema").status_code, 403)
        self.assertEqual(self.client.post(f"{path}/entities/Disease", json={"name": "样例"}).status_code, 403)
        self.assertEqual(self.sign_in("ops").status_code, 200)
        self.assertIn('href="#graph"', self.client.get("/admin").text)
        self.assertFalse(self.client.get(f"{path}/schema").json()["writable"])
        self.assertEqual(self.client.get(f"{path}/entities/Disease").status_code, 503)
        graph = Mock()
        graph.create_entity.return_value = {"id": "record-id"}
        with patch.object(main.app.state, "graph_management", graph):
            endpoint = f"{path}/entities/Disease"
            self.assertEqual(self.client.post(endpoint, headers={"Origin": "https://untrusted.invalid"},
                                              json={"name": "样例"}).status_code, 403)
            self.assertEqual(self.client.post(f"{path}/entities/Unknown", json={"name": "样例"}).status_code, 422)
            graph.create_entity.assert_not_called()
            self.assertEqual(self.client.post(endpoint, json={"name": " 样例 "}).status_code, 201)
            graph.create_entity.assert_called_once_with("ops", "Disease", "样例", {})

    def test_graph_batch_deletion_requires_admin_and_distinct_versions(self):
        endpoint = "/api/v1/admin/graph/entities/Disease/disease-id/relations/batch-delete"
        first = {"id": "first", "revision": "a" * 64}
        second = {"id": "second", "revision": "b" * 64}
        payload = {"items": [first, second]}
        self.assertEqual(self.client.post(endpoint, json=payload).status_code, 401)
        self.sign_in("support")
        self.assertEqual(self.client.post(endpoint, json=payload).status_code, 403)
        self.sign_in("ops")
        graph = Mock()
        with patch.object(main.app.state, "graph_management", graph):
            self.assertEqual(self.client.post(endpoint, json=payload, headers={"Origin": "https://untrusted.invalid"}).status_code, 403)
            self.assertEqual(self.client.post(endpoint, json={"items": [first, first]}).status_code, 422)
            self.assertEqual(self.client.post(endpoint, json={"items": [{**first, "revision": "old"}]}).status_code, 422)
            graph.delete_relations.assert_not_called()
            graph.delete_relations.side_effect = GraphEditConflict("记录已被修改，请重新打开后再试。")
            self.assertEqual(self.client.post(endpoint, json=payload).status_code, 409)
            graph.delete_relations.side_effect = None
            self.assertEqual(self.client.post(endpoint, json=payload).status_code, 204)
            graph.delete_relations.assert_called_with("ops", "Disease", "disease-id", {"first": "a" * 64, "second": "b" * 64})

    def test_admin_edits_metadata_and_both_roles_can_change_usage(self):
        filename = "睡眠 资料 #1.pdf"
        original = self.documents_path / filename
        original.write_bytes(b"original")
        (self.documents_path / "readme.txt").touch()
        directory = "/api/v1/admin/documents"
        item_url = f"{directory}/{quote(filename)}"
        update = {"title": "睡眠研究", "category": "慢病管理", "source": "内部试用资料",
                  "enabled": False, "revision": 0}
        for account, expected in ((None, 401), ("support", 403)):
            if account:
                self.sign_in(account)
            self.assertEqual(self.client.get(directory).status_code, expected)
            self.assertEqual(self.client.put(item_url, json=update).status_code, expected)

        self.sign_in("ops")
        initial = self.client.get(directory)
        self.assertEqual(initial.headers["cache-control"], "no-store")
        self.assertEqual(initial.json(), [{"filename": filename, "title": "睡眠 资料 #1", "category": "未分类",
                                          "source": "", "enabled": True, "revision": 0}])
        self.assertEqual(self.client.put(item_url, json={**update, "title": " "}).status_code, 422)
        self.assertEqual(self.client.put(item_url, json={**update, "enabled": "false"}).status_code, 422)
        self.assertEqual(self.client.put(f"{directory}/unknown.pdf", json=update).status_code, 404)
        self.assertEqual(self.client.put(item_url, json=update, headers={"Origin": "https://other.invalid"}).status_code, 403)
        disabled = self.client.put(item_url, json=update)
        self.assertEqual(disabled.status_code, 200)
        self.assertEqual(disabled.json(), {**update, "revision": 1, "filename": filename})
        self.assertEqual(self.client.put(item_url, json=update).status_code, 409)
        self.assertEqual(self.client.get(directory).json(), [disabled.json()])
        fresh = SQLiteDocumentCatalog(self.catalog_path, self.documents_path)
        self.assertEqual(fresh.disabled_sources(), (filename,))
        analysis = "/api/v1/maintenance/documents/analysis"
        usage = f"/api/v1/maintenance/documents/{quote(filename)}/usage"
        self.assertEqual(self.client.get(analysis).status_code, 403)
        self.assertEqual(self.client.patch(usage, json={"enabled": True, "revision": 1}).status_code, 403)
        self.sign_in("support")
        self.assertIsNone(self.client.get(analysis).json()[0]["bm25_passages"])
        SQLiteLiteratureSearch(main.app.state.runtime_settings.literature_lexical_path).rebuild([
            Passage("indexed-1", filename, 1, "资料中的词法检索测试片段。"),
        ])
        self.assertEqual(self.client.get(analysis).json()[0]["bm25_passages"], 1)
        self.assertEqual(self.client.patch(usage, json={"enabled": True, "revision": 0}).status_code, 409)
        self.assertEqual(self.client.patch(usage, json={"enabled": True, "revision": 1, "title": "改名"}).status_code, 422)
        enabled = self.client.patch(usage, json={"enabled": True, "revision": 1})
        self.assertEqual(enabled.json(), {**update, "filename": filename, "enabled": True, "revision": 2})
        self.assertEqual(fresh.disabled_sources(), ())
        self.assertEqual(original.read_bytes(), b"original")
        events = self.client.get("/api/v1/maintenance/history").json()
        self.assertEqual([event["actor"] for event in events], ["support", "ops"])
        self.assertEqual(events[-1]["detail"]["enabled"], {"before": True, "after": False})

    def test_business_settings_and_incident_diagnostics_follow_role_permissions(self):
        settings_url = "/api/v1/maintenance/settings"
        incidents_url = "/api/v1/maintenance/incidents"
        diagnostics_url = "/api/v1/maintenance/diagnostics"
        self.sign_in("ops")
        change = {"revision": 0, "notice": "试用工作台", "health_examples": ["示例一"], "product_examples": []}
        self.assertEqual(self.client.put(settings_url, json=change).status_code, 403)
        self.assertEqual(self.client.get(diagnostics_url).status_code, 403)
        self.assertEqual(self.client.get(incidents_url).status_code, 403)
        self.sign_in("support")
        self.assertEqual(self.client.put(settings_url, json=change).json()["revision"], 1)
        self.assertEqual(self.client.put(settings_url, json=change).status_code, 409)
        self.visit()
        self.assertEqual(self.client.get("/api/v1/consult/settings").json(), {**change, "revision": 1})
        self.assertEqual(self.client.get(settings_url).status_code, 401)
        with patch("health_qa.interfaces.api.qa._ask_legacy", return_value=QuestionAnswer("service_unavailable", "故障")):
            self.assertEqual(self.client.post("/api/v1/qa", json={"question": "不应出现在事件中"}).status_code, 503)
        self.sign_in("support")
        incident = next(row for row in self.client.get(incidents_url).json() if row["code"] == "qa_unavailable")
        self.assertEqual(incident["status"], "open")
        self.assertEqual(self.client.put(f"{incidents_url}/qa_unavailable",
                                        json={"status": "resolved", "note": "内部处理备注"}).status_code, 200)
        diagnostics = self.client.get(diagnostics_url)
        self.assertEqual(diagnostics.json()["events"][0]["status"], "resolved")
        self.assertNotIn("内部处理备注", diagnostics.text)
        self.assertNotIn("不应出现在事件中", diagnostics.text)

    def test_admin_intake_flows_to_maintenance_review_with_evidence(self):
        url = "/api/v1/maintenance"
        intake = "/api/v1/admin"
        self.assertEqual(self.client.get(f"{intake}/faq").status_code, 401)
        self.sign_in("ops")
        self.assertEqual(self.client.get(f"{url}/faq").status_code, 403)
        self.assertEqual(self.client.get(f"{intake}/faq").json(), [])
        pdf = {"headers": {"Content-Type": "application/pdf"}, "content": b"%PDF-1.7 test fixture"}
        self.assertEqual(self.client.post(f"{intake}/documents", params={"filename": "../x.pdf"}, **pdf).status_code, 422)
        self.assertEqual(self.client.post(f"{intake}/documents", params={"filename": "样例.pdf"}, **pdf).status_code, 201)
        self.assertEqual(self.client.post(f"{intake}/documents", params={"filename": "样例.pdf"}, **pdf).status_code, 409)
        filename = "样例.pdf"
        pdf_url = f"{intake}/documents/{quote(filename)}/file"
        self.assertEqual(self.client.get(pdf_url).content, pdf["content"])
        self.assertTrue(self.client.get(pdf_url).headers["content-disposition"].startswith("inline"))
        ingestion = f"{intake}/ingestion-jobs"
        self.assertEqual(self.client.post(ingestion, json={"filename": filename, "kind": "evaluate"}).status_code, 422)
        with patch.object(main.app.state.literature, "maintain_index", return_value={"indexed": 1, "lexical": 1}):
            accepted = self.client.post(ingestion, json={"filename": filename})
            self.assertEqual(accepted.status_code, 202)
            self.assertEqual(self.client.get(f"{url}/jobs").status_code, 403)
            self.sign_in("support")
            self.assertEqual(self.client.get(f"{url}/jobs").json()[0]["id"], accepted.json()["id"])
            self.assertEqual(self.client.get(f"{url}/documents/analysis").json()[0]["index_job"]["id"], accepted.json()["id"])
            self.assertEqual(self.client.post(ingestion, json={"filename": filename}).status_code, 403)
            self.assertEqual(self.client.post(f"{intake}/documents", params={"filename": "另一个.pdf"}, **pdf).status_code, 403)
            self.assertEqual(self.client.get(pdf_url).status_code, 403)
            self.assertEqual(self.client.get(f"{url}/documents").json(), [filename])
        passage = Passage("p1", filename, 1, "这份测试资料包含可逐字核对的文本。")
        draft = {"question": "样例写了什么", "answer": "测试资料。", "scope": "仅限样例", "aliases": [],
                 "keywords": [], "passage_id": passage.id, "quote": passage.text}
        with patch("health_qa.interfaces.api.maintenance.extract", return_value=[passage]):
            self.sign_in("ops")
            self.assertEqual(self.client.get(f"{intake}/faq/passages", params={"filename": filename, "page": 1})
                             .json()[0]["text"], passage.text)
            self.assertEqual(self.client.post(f"{intake}/faq", json={"filename": filename, "entry": draft, "entry_id": "existing"}).status_code, 422)
            self.assertEqual(self.client.post(f"{intake}/faq", json={"filename": filename, "entry": draft}).json(), {"saved": 1})
            admin_faq = self.client.get(f"{intake}/faq")
            self.assertEqual(admin_faq.headers["cache-control"], "no-store")
            self.assertEqual(admin_faq.json()[0]["status"], "pending")
            self.assertEqual(admin_faq.json()[0]["passage"]["text"], passage.text)
            self.assertNotIn("revision", admin_faq.json()[0])
            self.sign_in("support")
            self.assertEqual(self.client.get(f"{intake}/faq").status_code, 403)
            row = self.client.get(f"{url}/faq").json()[0]
            self.assertEqual(row["status"], "pending")
            self.assertEqual(self.client.get(f"{url}/documents/analysis").json()[0]["faq_counts"], {"pending": 1})
            endpoint = f"{url}/faq/{row['id']}"
            self.assertEqual(self.client.put(endpoint, json={"action": "publish", "revision": row["revision"]}).status_code, 200)
            self.assertEqual(self.client.put(endpoint, json={"action": "disable", "revision": row["revision"]}).status_code, 409)
            published = self.client.get(f"{url}/faq").json()[0]
            self.assertEqual(published["status"], "published")
            self.assertEqual(main.app.state.maintenance_faq.search(draft["question"], [])[0].passage, passage)
            update = {"filename": filename, "entry_id": row["id"], "revision": published["revision"],
                      "entry": {**draft, "aliases": ["可以如何理解样例？"]}}
            self.assertEqual(self.client.post(f"{url}/faq", json=update).json(), {"saved": 1})
            self.assertEqual(self.client.post(f"{url}/faq", json=update).status_code, 409)
            pending = self.client.get(f"{url}/faq").json()[0]
            self.assertEqual(pending["status"], "pending")
            self.assertEqual(main.app.state.maintenance_faq.search(draft["question"], []), [])
            self.assertEqual(self.client.put(endpoint, json={"action": "publish", "revision": pending["revision"]}).status_code, 200)
            republished = self.client.get(f"{url}/faq").json()[0]
            self.assertEqual(self.client.put(endpoint, json={"action": "disable", "revision": republished["revision"]}).status_code, 200)
            self.assertEqual(main.app.state.maintenance_faq.search(draft["question"], []), [])

    def test_maintenance_job_failure_is_persisted_without_internal_exception_text(self):
        self.sign_in("support")
        entered, release = Event(), Event()

        def fail(*args):
            entered.set()
            release.wait(3)
            raise RuntimeError("private traceback or credential")

        with patch.object(main.app.state.literature, "rebuild_lexical", side_effect=fail):
            try:
                url = "/api/v1/maintenance/jobs"
                self.assertEqual(self.client.post(url, json={"kind": "rebuild_bm25"}).status_code, 202)
                self.assertTrue(entered.wait(3))
                self.assertEqual(self.client.post(url, json={"kind": "rebuild_bm25"}).status_code, 409)
            finally:
                release.set()
            deadline = monotonic() + 3
            while monotonic() < deadline:
                response = self.client.get(url)
                if response.json()[0]["state"] == "failed":
                    break
                sleep(0.01)
            self.assertEqual(response.json()[0]["state"], "failed")
            self.assertNotIn("private traceback or credential", response.text)
            logging.getLogger("health_qa.application.maintenance").warning("Sensitive free-form message: test-secret")
            logs_url = "/api/v1/maintenance/logs"
            response = self.client.get(logs_url)
            self.assertEqual(response.headers["cache-control"], "no-store")
            self.assertIn("Maintenance job 1 failed (RuntimeError)", response.text)
            self.assertNotIn("test-secret", response.text)
            self.assertNotIn("private traceback or credential", response.text)
            self.sign_in("ops")
            self.assertEqual(self.client.get(logs_url).status_code, 403)


class DemoWorkbenchTest(unittest.TestCase):
    def test_local_demo_credentials_only_fill_backend_roles(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        settings = Settings(_env_file=None, internal_accounts_path=folder / "unconfigured.sqlite3", neo4j_password="",
                            deepseek_api_key="", qa_agent_enabled=False, document_catalog_path=folder / "catalog.sqlite3",
                            consultation_database_path=folder / "consultations.sqlite3",
                            internal_demo_accounts_enabled=True)
        self.enterContext(patch.object(main, "Settings", return_value=settings))
        with TestClient(main.app, base_url="http://127.0.0.1", client=("127.0.0.1", 8888),
                        follow_redirects=False) as local:
            remote = TestClient(main.app, base_url="http://127.0.0.1", client=("203.0.113.9", 8888),
                                follow_redirects=False)
            self.addCleanup(remote.close)
            demo = local.get("/auth/demo-accounts")
            self.assertEqual(demo.headers["cache-control"], "no-store")
            self.assertEqual(demo.status_code, 200)
            self.assertEqual(len(demo.json()), 2)
            self.assertEqual(remote.get("/auth/demo-accounts").status_code, 404)
            self.assertEqual(local.get("http://other.invalid/auth/demo-accounts").status_code, 404)
            self.assertEqual(local.get("/auth/demo-accounts", headers={"X-Forwarded-For": "127.0.0.1"}).status_code, 404)
            self.assertEqual(local.get("/auth/demo-accounts", headers={"Origin": "http://other.invalid"}).status_code, 403)
            for account, home in zip(demo.json(), ("/admin", "/maintenance"), strict=True):
                credentials = {key: account[key] for key in ("username", "password")}
                self.assertNotIn(account["password"], local.get("/login").text)
                self.assertEqual(remote.post("/auth/login", json=credentials).status_code, 401)
                self.assertEqual(local.post("/auth/login", json=credentials).json(), {"redirect": home})
                self.assertEqual(local.get(home).status_code, 200)
                token = local.cookies.get(COOKIE_NAME)
                self.assertEqual(remote.get(home, headers={"Cookie": f"{COOKIE_NAME}={token}"}).status_code, 303)
                local.post("/auth/logout")
            self.assertFalse(settings.internal_accounts_path.exists())
