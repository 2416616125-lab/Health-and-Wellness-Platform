import argparse
import json
from hashlib import file_digest
from pathlib import Path
from statistics import mean
import sys

from pypdf.errors import PdfReadError

from health_qa.application.hybrid_retrieval import HybridLiteratureSearch
from health_qa.application.literature import LiteratureRetrieval
from health_qa.config import Settings
from health_qa.infrastructure.retrieval.lexical import SQLiteLiteratureSearch
from health_qa.infrastructure.retrieval.local_hybrid import create_local_hybrid
from health_qa.infrastructure.retrieval.local_search import LocalLiteratureSearch
from health_qa.infrastructure.retrieval.milvus import MilvusLiteratureIndex
from health_qa.infrastructure.retrieval.pdf import read_pdf


# 批量处理目录中的 PDF 并更新向量索引；全部成功返回 0，存在失败返回 1。
def index_directory(
    directory: Path, retrieval: LiteratureRetrieval, index: MilvusLiteratureIndex
) -> int:
    files = sorted(
        (file for file in directory.iterdir() if file.is_file() and file.suffix.lower() == ".pdf"),
        key=lambda file: (len(file.name), file.name),
    )
    seen = {}
    failed = duplicate = indexed = existing = 0
    for file in files:
        try:
            with file.open("rb") as stream:
                fingerprint = file_digest(stream, "sha256").hexdigest()
            if fingerprint in seen:
                duplicate += 1
                print(f"跳过重复文件 {file.name}（已保留 {seen[fingerprint]}）", flush=True)
                continue
            passages = read_pdf(file)
            if not passages:
                raise ValueError("未提取到可检索文字")
        except (OSError, PdfReadError, ValueError) as error:
            failed += 1
            print(f"无法读取 {file.name}：{error}", file=sys.stderr, flush=True)
            continue

        present = index.existing_ids([passage.id for passage in passages])
        pending = [passage for passage in passages if passage.id not in present]
        count = retrieval.index_passages(pending) if pending else 0
        seen[fingerprint] = file.name
        indexed += count
        existing += len(present)
        print(f"{file.name} · 新增 {count} · 已有 {len(present)}", flush=True)

    print(
        f"共 {len(files)} 份 PDF · 已处理 {len(seen)} 份 · 重复 {duplicate} 份 · 失败 {failed} 份"
        f"\n新增 {indexed} 个片段 · 已有 {existing} 个片段",
        flush=True,
    )
    return 1 if failed else 0


# 执行文献检索回归并打印指标，返回是否未发生降级。
def evaluate(hybrid: HybridLiteratureSearch, cases_path: Path) -> bool:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("评估集不能为空。")
    route_names = ("dense", "lexical", "fusion", "rerank")
    ranks = {name: [] for name in route_names}
    times = {name: [] for name in route_names}
    degraded = set(hybrid.retrieve(cases[0]["question"], cases[0].get("keywords")).degraded)
    reordered = 0
    for case in cases:
        result = hybrid.retrieve(case["question"], case.get("keywords"))
        degraded.update(result.degraded)
        reordered += [item.passage.id for item in result.matches] != [
            item.passage.id for item in result.fused[:3]
        ]
        for name, matches in zip(route_names, (result.dense, result.lexical, result.fused, result.matches), strict=True):
            rank = next((
                index for index, match in enumerate(matches[:3], 1)
                if case["source"] in match.passage.source
                and all("".join(phrase.casefold().split()) in "".join(match.passage.text.casefold().split())
                        for phrase in case["phrases"])
            ), None)
            ranks[name].append(rank)
            times[name].append(result.elapsed.get(name, 0))
        print(case["name"], " ".join(f"{name}={ranks[name][-1] or '-'}" for name in route_names))
    for name in route_names:
        hits = sum(rank is not None for rank in ranks[name])
        mrr = mean(1 / rank if rank else 0 for rank in ranks[name])
        print(f"{name}: hit@3 {hits}/{len(cases)}, MRR@3 {mrr:.3f}, 阶段均时 {mean(times[name])*1000:.1f} ms")
    if degraded:
        print("检索降级：" + "、".join(sorted(degraded)))
    print(f"重排改变 Top-3 顺序或候选：{reordered}/{len(cases)}")
    return not degraded


# 解析文献入库、索引或评估命令并执行，在终端输出统计或错误。
def main() -> None:
    settings = Settings()
    parser = argparse.ArgumentParser(description="导入 PDF 或检索文献片段")
    parser.add_argument("--model", type=Path, default=settings.literature_model_path)
    parser.add_argument("--database", type=Path)
    parser.add_argument("--lexical", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index").add_argument("pdf", type=Path)
    commands.add_parser("index-dir").add_argument("directory", type=Path)
    commands.add_parser("build-lexical", help="从现有向量库重建 BM25 词法索引")
    commands.add_parser("evaluate", help="用同一批问题对比双路召回、融合与重排").add_argument("cases", type=Path)
    search = commands.add_parser("search")
    search.add_argument("question")
    search.add_argument("--limit", type=int, default=3)
    search.add_argument("--hybrid", action="store_true")
    search.add_argument("--keyword", action="append", default=[])
    args = parser.parse_args()
    if args.command == "index-dir" and not args.directory.is_dir():
        parser.error(f"目录不存在：{args.directory}")

    database_path = args.database or settings.literature_database_path
    lexical_path = args.lexical
    if lexical_path is None:
        lexical_path = (Path(str(database_path) + ".fts.sqlite3")
                        if database_path.resolve() != settings.literature_database_path.resolve()
                        else settings.literature_lexical_path)
    if lexical_path.resolve() == database_path.resolve():
        parser.error("词法索引必须使用独立文件。")
    if args.command == "evaluate" or (args.command == "search" and args.hybrid):
        dense = LocalLiteratureSearch(args.model, database_path)
        hybrid = create_local_hybrid(settings.model_copy(update={"literature_lexical_path": lexical_path}), dense)
        try:
            if args.command == "evaluate":
                sys.exit(0 if evaluate(hybrid, args.cases) else 1)
            result = hybrid.retrieve(args.question, args.keyword, limit=args.limit)
            if result.degraded:
                print("检索降级：" + "、".join(result.degraded))
            for match in result.matches:
                print(f"{match.passage.source} · PDF 第 {match.passage.page} 页 · "
                      f"融合 {match.fusion_score} · 重排 {match.rerank_score}")
                print(match.passage.text)
        finally:
            dense.close()
        return

    if args.command != "build-lexical":
        from health_qa.infrastructure.retrieval.embeddings import BgeM3Embedder

        embedder = BgeM3Embedder(args.model.resolve())

    index = MilvusLiteratureIndex(database_path.resolve())
    try:
        lexical = SQLiteLiteratureSearch(lexical_path)
        if args.command == "build-lexical":
            if not index.client.has_collection(index.collection):
                parser.error("向量库没有文献集合，请先导入 PDF。")
            print(f"已重建 {lexical.rebuild(index.iter_passages())} 个词法片段")
            return
        retrieval = LiteratureRetrieval(embedder, index)
        if args.command == "index":
            passages = read_pdf(args.pdf)
            lexical.mark_stale()
            count = retrieval.index_passages(passages)
            print(f"已索引 {count} 个片段")
            print(f"已重建 {lexical.rebuild(index.iter_passages())} 个词法片段")
        elif args.command == "index-dir":
            lexical.mark_stale()
            status = index_directory(args.directory, retrieval, index)
            print(f"已重建 {lexical.rebuild(index.iter_passages())} 个词法片段")
            sys.exit(status)
        else:
            results = retrieval.search(args.question, args.limit)
            for match in results:
                passage = match.passage
                print(f"{passage.source} · PDF 第 {passage.page} 页 · 相似度 {match.score:.3f}")
                print(f"{passage.text}\n")
            if not results:
                print("当前索引没有可返回的片段。")
    finally:
        index.close()


if __name__ == "__main__":
    main()
