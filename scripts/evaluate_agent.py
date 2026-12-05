"""Replay the frozen acceptance questions through an in-process API with configured dependencies."""
import argparse
import json
import logging
import os
import re
import shutil
from contextlib import ExitStack
from functools import cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from health_qa.config import Settings
from health_qa.infrastructure.retrieval.faq_store import SQLiteFAQ
from health_qa.infrastructure.retrieval.pdf import read_pdf
from health_qa.main import app


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/agent_cutover.json"
REFERENCE = re.compile(r"\[(G?\d+)\]")
FAQ_QUESTION = "中国H型高血压患者睡眠质量差的比例是多少？"


class ToolTrace(logging.Handler):
    # 初始化日志处理器和空的事件列表，供验收脚本记录调用。
    def __init__(self):
        super().__init__()
        self.events = []

    # 将一条日志格式化后追加到内存事件列表，无返回值。
    def emit(self, record):
        self.events.append(record.getMessage())


# 按文件名读取项目资料中的 PDF 片段，重复读取时使用缓存。
@cache
def pdf_passages(name):
    return read_pdf(ROOT / "data" / name)


# 检查引文确实存在于对应文件和页码，返回核对是否通过。
def verified_source(source):
    # 移除文本中的空白，返回便于对照 PDF 排版的文本。
    def compact(text):
        return "".join(text.split())

    if not (ROOT / "data" / source["source"]).is_file():
        return False
    quote = compact(source["text"])
    return bool(quote) and any(
        item.page == source["page"] and quote in compact(item.text)
        for item in pdf_passages(source["source"])
    )


# 检查一轮答复的状态、正文、来源和必要的工具行为，返回发现的问题列表。
def check(step, code, body, trace, agent):
    issues = []
    if code != 200 or body.get("status") != step.get("status", "ok"):
        issues.append(f"unexpected status: {code} {body.get('status')}")
    answer = body.get("answer", "")
    graph = body.get("graph_sources", [])
    sources = body.get("sources", [])
    citations = set(REFERENCE.findall(answer))
    valid = {item["id"] for item in graph} | {str(i + 1) for i in range(len(sources))}
    if citations - valid:
        issues.append("unresolved citations")
    if any(not verified_source(item) for item in sources):
        issues.append("source could not be verified on the stated page")
    if not any(word in answer for word in step["keywords"]):
        issues.append("expected answer content missing")
    if step.get("no_evidence") and (graph or sources or any(
        "tool result call_id=" in event for event in trace
    )):
        issues.append("unexpected evidence or tool use")
    if "literature" in step:
        name, page = step["literature"]
        if not any(name in item["source"] and page == item["page"] and str(i + 1) in citations
                   for i, item in enumerate(sources)):
            issues.append("expected cited document page missing")
    if agent:
        for key in ("graph", "also_graph"):
            if key in step:
                entity, relation = step[key]
                if not any(item["entity"] == entity and item["relation"] == relation
                           and item["id"] in citations and (item["values"] or item.get("total")) for item in graph):
                    issues.append(f"expected cited graph evidence missing: {entity} {relation}")
        successful = [
            event.split(" tool=", 1)[1].split(" ", 1)[0] for event in trace
            if "tool result call_id=" in event and event.endswith("status=ok")
        ]
        if step.get("tool") and step["tool"] not in successful:
            issues.append(f"expected successful tool missing: {step['tool']}")
        if step.get("dependent"):
            graph_tool = "lookup_symptom_diseases"
            literature_tool = "search_literature"
            if graph_tool not in successful or literature_tool not in successful or (
                successful.index(graph_tool) >= successful.index(literature_tool)
            ):
                issues.append("dependent tools did not succeed in order")
            elif sum("model receives tool results" in event for event in trace) < 2:
                issues.append("dependent tools did not run across separate model turns")
    return issues


# 用一个或多个会话执行同一用例，返回逐步的响应、用时、模型尝试次数和检查结果。
def replay(client, case, trace, agent, requests):
    session = str(uuid4())
    results = []
    for step in case["steps"]:
        if step.get("new_session"):
            session = str(uuid4())
        trace.events.clear()
        calls_before = len(requests)
        started = perf_counter()
        response = client.post("/api/v1/qa", json={"question": step["question"], "session_id": session})
        seconds = perf_counter() - started
        body = response.json()
        results.append({
            "question": step["question"],
            "http": response.status_code,
            "response": body,
            "errors": check(step, response.status_code, body, trace.events, agent),
            "seconds": round(seconds, 3),
            "model_requests": len(requests) - calls_before,
            "model_attempts": requests[calls_before:],
            "tool_trace": list(trace.events),
        })
    return results


# 返回一个临时替换 HTTP 客户端发送方法的上下文，统计模型请求。
def trace_model_requests(client_type, requests):
    send = client_type.send

    # 调用原有发送方法，返回 HTTP 响应并记录模型请求状态；遇到意外目的地时抛异常。
    def count_send(client, request, *args, **kwargs):
        if request.url.host == "testserver":
            return send(client, request, *args, **kwargs)
        if request.url.host != "api.deepseek.com" or request.url.scheme != "https":
            raise RuntimeError("Evaluation attempted an unexpected HTTP destination")
        try:
            response = send(client, request, *args, **kwargs)
        except Exception as error:
            requests.append({"error": type(error).__name__})
            raise
        requests.append({"http": response.status_code})
        return response

    return patch.object(client_type, "send", count_send)


# 逐种问答模式重放用例，将详细结果追加到 JSONL 文件并打印摘要。
def evaluate(cases, modes, output, faq_path):
    logger = logging.getLogger("health_qa.application.agents.consultation_agent")
    trace = ToolTrace()
    logger.addHandler(trace)
    logger.setLevel(logging.INFO)
    requests = []
    with ExitStack() as stack:
        report = stack.enter_context(output.open("a", encoding="utf-8"))
        stack.enter_context(trace_model_requests(httpx.Client, requests))
        if find_spec("httpx2") is not None:
            stack.enter_context(trace_model_requests(import_module("httpx2").Client, requests))
        for mode in modes:
            overrides = {
                "QA_AGENT_ENABLED": str(mode == "agent").lower(),
                "FAQ_DATABASE_PATH": str(faq_path),
                "INTERNAL_ACCOUNTS_PATH": str(faq_path.with_name("replay-accounts.sqlite3")),
            }
            with patch.dict(os.environ, overrides), TestClient(app) as client:
                client.get("/").raise_for_status()
                for case in cases:
                    for attempt in (1, 2):
                        rows = replay(client, case, trace, mode == "agent", requests)
                        failed = sum(bool(row["errors"]) for row in rows)
                        record = {"mode": mode, "id": case["id"], "attempt": attempt, "steps": rows}
                        report.write(json.dumps(record, ensure_ascii=False) + "\n")
                        report.flush()
                        print(f"{mode} {case['id']} #{attempt} {len(rows) - failed}/{len(rows)}", flush=True)
                        if not failed:
                            break


# 解析模式、用例和输出参数，并通过访客入口和 FAQ 副本执行验收。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "legacy", "agent"), default="both")
    parser.add_argument("--case", action="append", help="Run only this case ID (repeatable).")
    parser.add_argument("--output", type=Path, required=True, help="Append detailed JSON Lines results here.")
    args = parser.parse_args()
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if args.case:
        selected = set(args.case)
        if selected - {case["id"] for case in cases}:
            parser.error("unknown case ID")
        cases = [case for case in cases if case["id"] in selected]
    modes = ("legacy", "agent") if args.mode == "both" else (args.mode,)
    os.chdir(ROOT)
    with TemporaryDirectory(prefix="health-qa-cutover-") as directory:
        faq_path = Path(directory) / "faq.sqlite3"
        source = Settings().faq_database_path
        if source.is_file():
            shutil.copyfile(source, faq_path)
        if any(case.get("faq") for case in cases):
            store = SQLiteFAQ(faq_path)
            entry = next(entry for entry in store.list_entries() if entry["question"] == FAQ_QUESTION)
            if entry["status"] != "published" and not store.change_status(entry["id"], "published"):
                parser.error("the FAQ acceptance sample must be pending or published")
        evaluate(cases, modes, args.output, faq_path)


if __name__ == "__main__":
    main()
