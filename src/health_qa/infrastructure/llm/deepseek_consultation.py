import json
import logging
from contextlib import closing
from functools import lru_cache
from typing import Literal

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage, message_chunk_to_message
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, DefaultAsyncHttpxClient, DefaultHttpxClient, OpenAIError

from health_qa.application.agents.consultation_agent import ConsultationModelUnavailable


logger = logging.getLogger(__name__)
JSON_RESPONSE_FORMAT = {"type": "json_object"}
JSON_REPAIR_TOKENS = 2400


def _complete_tool_arguments(args: str | None) -> bool:
    try:
        return isinstance(json.loads(args or ""), dict)
    except ValueError:
        return False


class DeepSeekConsultationModel:
    # 配置 DeepSeek 对话客户端与 JSON 规划模式，并初始化依赖健康状态。
    def __init__(self, api_key: str, model: str, *, trust_env: bool = True):
        self.health_status = "not_checked"
        transport = {} if trust_env else {
            "http_client": DefaultHttpxClient(timeout=12.0, trust_env=False),
            "http_async_client": DefaultAsyncHttpxClient(timeout=12.0, trust_env=False),
        }
        self._model = ChatOpenAI(
            api_key=api_key,
            model=model,
            temperature=0.2,
            base_url="https://api.deepseek.com",
            use_responses_api=False,
            extra_body={"thinking": {"type": "disabled"}, "max_tokens": 1200},
            timeout=12.0,
            max_retries=0,
            **transport,
        )
        self._routing_model = self._model.bind(
            response_format=JSON_RESPONSE_FORMAT,
            extra_body={"thinking": {"type": "disabled"}, "max_tokens": 1200},
            timeout=10.0,
        )

    # 给模型附上可调用工具的描述及参数，返回兼容 LangChain 调用接口的对象。
    def bind_tools(self, tools):
        # 把 LangChain 工具的名称、用途和参数发给模型，模型回复中的工具调用再由应用执行。
        # 通过原生请求体启用 JSON 模式，同时保留现有工具定义和常规 Chat Completions 调用。
        options = {"extra_body": {**self._model.extra_body, "response_format": JSON_RESPONSE_FORMAT}}
        bound = self._model.bind_tools(tools, **options) if tools else self._model.bind(**options)

        @lru_cache(maxsize=2)
        def repair(mode: Literal["tools", "answer"]):
            retry_options = {
                "temperature": 0,
                "extra_body": {**options["extra_body"], "max_tokens": JSON_REPAIR_TOKENS},
            }
            if mode == "tools" and tools:
                return self._model.bind_tools(tools, **retry_options)
            return self._model.bind(**retry_options)

        # 提交一轮对话消息，返回可能含工具调用的模型消息，可报告开始生成的进度。
        def invoke(messages, *, stream_progress=None, repair_mode: Literal["tools", "answer"] | None = None):
            target = repair(repair_mode) if repair_mode else bound
            return self._invoke(target, messages, stream_progress=stream_progress)

        return RunnableLambda(invoke)

    # 请求模型生成意图规划 JSON 文本。临时连接故障时重试一次。
    def request_route(self, prompt: str, payload: str) -> str:
        messages = [SystemMessage(content=prompt), HumanMessage(content=payload)]
        try:
            return self._invoke(self._routing_model, messages).text
        except ConsultationModelUnavailable as error:
            if not isinstance(error.__cause__, APIConnectionError):
                raise
            return self._invoke(self._routing_model, messages).text

    # 请求 JSON 形式的审核、补写或草稿数据，返回原始文本供调用方验证。
    def request_json(self, prompt: str, payload: str) -> str:
        json_model = self._model.bind(
            response_format=JSON_RESPONSE_FORMAT,
            extra_body={"thinking": {"type": "disabled"}, "max_tokens": JSON_REPAIR_TOKENS},
        )
        messages = [SystemMessage(content=prompt), HumanMessage(content=payload)]
        try:
            return self._invoke(json_model, messages).text
        except ConsultationModelUnavailable:
            return self._invoke(json_model, messages).text

    # 执行普通调用或拼接模型流式片段，返回完整消息并记录健康状态。
    def _invoke(self, runnable, messages, *, stream_progress=None):
        try:
            if stream_progress is None:
                reply = runnable.invoke(messages)
            else:
                with closing(runnable.stream(messages)) as chunks:
                    reply = next(chunks, None)
                    if reply is None:
                        self.health_status = "unavailable"
                        logger.warning("DeepSeek consultation stream returned no chunks")
                        raise ConsultationModelUnavailable("DeepSeek returned an empty stream")
                    stream_progress()
                    # 模型会把文本或工具参数分多块发送。在这里先拼成完整消息，再交给工作流判断。
                    for chunk in chunks:
                        reply += chunk
                    # SDK 可将残缺的工具 JSON 补齐后解码。以拼接后的原始参数为准。
                    invalid_arguments = isinstance(reply, AIMessageChunk) and any(
                        not _complete_tool_arguments(call.get("args")) for call in reply.tool_call_chunks
                    )
                reply = message_chunk_to_message(reply)
                if invalid_arguments:
                    reply.response_metadata["invalid_tool_arguments"] = True
        except OpenAIError as error:
            self.health_status = "unavailable"
            logger.warning(
                "DeepSeek consultation request failed (%s, HTTP %s)",
                type(error).__name__, getattr(error, "status_code", None),
            )
            raise ConsultationModelUnavailable from error
        self.health_status = "ready"
        return reply

    # 关闭同步及异步 HTTP 客户端，无返回值。
    async def close(self) -> None:
        try:
            self._model.root_client.close()
        finally:
            await self._model.root_async_client.close()
