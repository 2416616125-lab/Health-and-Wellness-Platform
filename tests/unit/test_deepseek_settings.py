import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from httpx import Client, MockTransport, Request, Response
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from openai import APIConnectionError

from health_qa.config import Settings
from health_qa.infrastructure.llm.deepseek import DeepSeekLiteratureSummarizer
from health_qa.infrastructure.llm.deepseek_consultation import DeepSeekConsultationModel


class DeepSeekSettingsTest(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.config = folder / ".env"
        self.config.write_text("DEEPSEEK_API_KEY=file-test-key\nDEEPSEEK_API_KEY_SOURCE=dotenv\n")
        self.enterContext(patch.dict(os.environ, {"DEEPSEEK_API_KEY": "inherited-test-key"}, clear=True))

    def key(self, **overrides):
        return Settings(_env_file=self.config, **overrides).deepseek_api_key.get_secret_value()

    def test_project_mode_uses_the_project_credential(self):
        self.assertEqual(self.key(), "file-test-key")

    def test_explicit_overrides_preserve_offline_and_environment_startups(self):
        self.assertEqual(self.key(deepseek_api_key="constructor-test-key"), "constructor-test-key")
        self.assertEqual(self.key(deepseek_api_key_source="environment"), "inherited-test-key")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
            self.assertEqual(self.key(), "")

    def test_default_environment_mode_preserves_existing_precedence(self):
        self.config.write_text("DEEPSEEK_API_KEY=file-test-key\n")
        self.assertEqual(self.key(), "inherited-test-key")

    def test_project_mode_never_falls_back_to_an_inherited_key_when_file_key_is_missing(self):
        self.config.write_text("DEEPSEEK_API_KEY_SOURCE=dotenv\n")
        self.assertEqual(self.key(), "")

    def test_direct_mode_configures_sync_and_async_clients(self):
        consultation = DeepSeekConsultationModel("test-key", "deepseek-flash", trust_env=False)
        summarizer = DeepSeekLiteratureSummarizer("test-key", "deepseek-flash", trust_env=False)
        try:
            self.assertEqual(consultation._model.temperature, 0.2)
            self.assertFalse(consultation._model.http_client.trust_env)
            self.assertFalse(consultation._model.http_async_client.trust_env)
            self.assertFalse(summarizer.client._client.trust_env)
        finally:
            asyncio.run(consultation.close())
            summarizer.close()

    def test_stream_reassembles_model_tool_fragments(self):
        model = DeepSeekConsultationModel("test-key", "deepseek-flash")
        chunks = [
            AIMessageChunk(content="", tool_call_chunks=[
                {"name": "search_literature", "args": '{"query":', "id": "tool1", "index": 0},
            ]),
            AIMessageChunk(content="", tool_call_chunks=[
                {"name": None, "args": '"调查"}', "id": None, "index": 0},
            ]),
        ]
        target = Mock()
        target.stream.return_value = (chunk for chunk in chunks)
        progress = Mock()
        try:
            response = model._invoke(target, [HumanMessage(content="请查原文")], stream_progress=progress)
            self.assertEqual(response.tool_calls[0]["args"], {"query": "调查"})
            self.assertEqual(response.tool_calls[0]["id"], "tool1")
            progress.assert_called_once_with()
            target.invoke.assert_not_called()
        finally:
            asyncio.run(model.close())

    def test_tool_loop_uses_json_mode_and_keeps_tool_definitions(self):
        model = DeepSeekConsultationModel("test-key", "deepseek-flash")
        tool = {"name": "query_sample", "description": "Query sample", "parameters": {"type": "object"}}
        try:
            with patch.object(model, "_invoke", return_value=AIMessage(content='{"kind":"insufficient"}')) as invoke:
                model.bind_tools([tool]).invoke([HumanMessage(content="Please return JSON")])
            binding = invoke.call_args.args[0]
            self.assertEqual(binding.kwargs["tools"][0]["function"]["name"], "query_sample")
            self.assertEqual(binding.kwargs["extra_body"]["response_format"], {"type": "json_object"})
            self.assertEqual(binding.kwargs["extra_body"]["thinking"], {"type": "disabled"})
        finally:
            asyncio.run(model.close())

    def test_stream_marks_tool_arguments_that_only_decode_as_partial_json(self):
        model = DeepSeekConsultationModel("test-key", "deepseek-flash")
        target = Mock()
        chunks = [
            AIMessageChunk(content="", tool_call_chunks=[
                {"name": "query_sample", "args": '{"entity":"示例病"', "id": "call", "index": 0},
            ]),
            AIMessageChunk(content="", response_metadata={"finish_reason": "stop"}),
        ]
        target.stream.return_value = (chunk for chunk in chunks)
        try:
            response = model._invoke(target, [HumanMessage(content="测试工具参数")], stream_progress=Mock())
            self.assertTrue(response.response_metadata["invalid_tool_arguments"])
        finally:
            asyncio.run(model.close())

    def test_routing_retries_temporary_connection_failure_before_choosing_fallback(self):
        model = DeepSeekConsultationModel("test-key", "deepseek-flash")
        routing = Mock()
        routing.invoke.side_effect = [
            APIConnectionError(request=Request("POST", "https://api.deepseek.com/chat/completions")),
            AIMessage(content='{"sources":["graph"]}'),
        ]
        try:
            with patch.object(model, "_routing_model", routing):
                self.assertEqual(model.request_route("选择检索路线", "{}"), '{"sources":["graph"]}')
            self.assertEqual(routing.invoke.call_count, 2)
        finally:
            asyncio.run(model.close())

    def test_json_recovery_changes_the_actual_request_and_preserves_the_required_tool_scope(self):
        request_bodies = []

        def reply(request):
            request_bodies.append(json.loads(request.content))
            return Response(200, json={
                "id": "local-test", "object": "chat.completion", "created": 1, "model": "local-model",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": '{"kind":"insufficient","message":"样例"}',
                }}],
            })

        with patch("health_qa.infrastructure.llm.deepseek_consultation.DefaultHttpxClient",
                   return_value=Client(transport=MockTransport(reply))):
            model = DeepSeekConsultationModel("local-test-key", "deepseek-flash", trust_env=False)
        try:
            tool = {"name": "query_sample", "description": "Sample", "parameters": {"type": "object"}}
            execute = model.bind_tools([tool])
            messages = [HumanMessage(content="测试 JSON 传输")]
            execute.invoke(messages)
            execute.invoke(messages, repair_mode="tools")
            execute.invoke(messages, repair_mode="answer")
        finally:
            asyncio.run(model.close())

        initial, tools, answer = request_bodies
        self.assertEqual([body["response_format"] for body in request_bodies], [{"type": "json_object"}] * 3)
        self.assertGreater(tools["max_tokens"], initial["max_tokens"])
        self.assertGreater(answer["max_tokens"], initial["max_tokens"])
        self.assertEqual(tools["temperature"], 0)
        self.assertEqual(answer["temperature"], 0)
        self.assertEqual(tools["tools"], initial["tools"])
        self.assertNotIn("tools", answer)
