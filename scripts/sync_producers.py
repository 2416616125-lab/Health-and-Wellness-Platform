import argparse
from pathlib import Path

from neo4j import GraphDatabase

from health_qa.config import Settings
from health_qa.infrastructure.graph.producer_data import load_producer_records, sync_producer_records


# 读取原始数据并打印修复范围。只有指定 --apply 时才写入 Neo4j 并核验。
def main() -> None:
    parser = argparse.ArgumentParser(description="用原始 medical.json 修复 Neo4j 厂商同名占位关系")
    parser.add_argument("source", type=Path, help="medical.json 文件路径")
    parser.add_argument("--apply", action="store_true", help="提交到项目配置的 Neo4j 数据库")
    args = parser.parse_args()

    rows = load_producer_records(args.source)
    candidates = sum(bool(row["candidates"]) for row in rows)
    relationships = sum(len(row["candidates"]) for row in rows)
    print(f"药品 {len(rows)} 种，含候选简称的 {candidates} 种（{relationships} 条），资料不足的 {len(rows) - candidates} 种。")
    if args.apply:
        settings = Settings()
        password = settings.neo4j_password.get_secret_value()
        with GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_username, password)) as driver:
            removed = sync_producer_records(driver, settings.neo4j_database, rows)
        print(f"已写入并核对 Neo4j {settings.neo4j_database}，移除旧关系 {removed} 条。")


if __name__ == "__main__":
    main()
