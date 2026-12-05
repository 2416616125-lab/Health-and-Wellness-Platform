import argparse
import asyncio
import json
from hashlib import file_digest
from pathlib import Path

from health_qa.application.faq_generation import FAQDrafts, generate_drafts, verified_entry
from health_qa.config import Settings
from health_qa.infrastructure.llm.deepseek_consultation import DeepSeekConsultationModel
from health_qa.infrastructure.retrieval.faq_store import SQLiteFAQ
from health_qa.infrastructure.retrieval.pdf import read_pdf


# 计算指定文件的 SHA-256，返回用于核对原文版本的摘要字符串。
def document_version(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


# 依据命令生成、导入、修订、列出、发布或停用 FAQ，结果写到文件或终端。
def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="生成并维护文档衍生的常见问答")
    parser.add_argument("--database", type=Path, default=settings.faq_database_path)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="从 PDF 生成待审核 JSON 清单")
    generate.add_argument("pdf", type=Path)
    generate.add_argument("output", type=Path)
    generate.add_argument("--page", type=int, help="只处理指定 PDF 页码")
    load = commands.add_parser("import", help="校验原文后将候选项写入数据库")
    load.add_argument("pdf", type=Path)
    load.add_argument("drafts", type=Path)
    revise = commands.add_parser("revise", help="修订单条候选问答并重新进入待审核状态")
    revise.add_argument("id")
    revise.add_argument("pdf", type=Path)
    revise.add_argument("drafts", type=Path)
    commands.add_parser("list", help="列出状态和待审核内容")
    for command in ("publish", "disable"):
        commands.add_parser(command).add_argument("id")
    args = parser.parse_args()
    store = SQLiteFAQ(args.database)

    if args.command == "generate":
        passages = [p for p in read_pdf(args.pdf) if args.page is None or p.page == args.page]
        if not passages:
            parser.error("所选 PDF 页面没有可提取的文字。")
        key = settings.deepseek_api_key.get_secret_value().strip()
        if not key:
            parser.error("请先配置 DEEPSEEK_API_KEY。")
        model = DeepSeekConsultationModel(key, settings.deepseek_model, trust_env=settings.deepseek_trust_env)
        try:
            drafts = generate_drafts(passages, model.request_json)
        finally:
            asyncio.run(model.close())
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(
                {"source": args.pdf.name, "version": document_version(args.pdf), **drafts.model_dump()},
                stream, ensure_ascii=False, indent=2,
            )
        print(f"已生成 {len(drafts.entries)} 条候选问答。")
    elif args.command in {"import", "revise"}:
        bundle = json.loads(args.drafts.read_text(encoding="utf-8"))
        version = document_version(args.pdf)
        if bundle.get("source") != args.pdf.name or bundle.get("version") != version:
            parser.error("清单与当前 PDF 的名称或版本不匹配。")
        passages = {p.id: p for p in read_pdf(args.pdf)}
        drafts = FAQDrafts.model_validate(bundle)
        entries = [verified_entry(draft, passages) for draft in drafts.entries]
        if args.command == "import":
            print(f"新增 {store.import_drafts(args.pdf.name, version, entries)} 条待审核问答。")
        else:
            if len(entries) != 1 or not store.revise(args.id, args.pdf.name, version, entries[0]):
                parser.error("修订须提供一条同一文档版本和标准问题的候选项，条目须处于待审核或已发布状态。")
            print("条目已修订，等待重新审核。")
    elif args.command == "list":
        entries = store.list_entries() if args.database.is_file() else []
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    elif not store.change_status(args.id, {"publish": "published", "disable": "disabled"}[args.command]):
        parser.error("条目不存在，或当前状态不可执行该操作。")
    else:
        print("已更新条目状态。")


if __name__ == "__main__":
    main()
