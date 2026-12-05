"""Replace legacy same-name graph placeholders with candidate or missing manufacturer records."""

import json
import re
from collections import defaultdict
from pathlib import Path

from neo4j import Driver, ManagedTransaction


COMPANY_SUFFIX = re.compile(r"(?:药业|制药|药厂|药集团)$")
SOURCE = "medical.json:drug_detail"

REMOVE_LEGACY = """
UNWIND $rows AS row
MATCH (d:Drug {name: row.drug})
WITH d, row ORDER BY row.drug
SET d.producer_source_details = row.details
WITH d, row
MATCH (d)-[r:drugs_of]->(p)
WHERE (p:Producer AND d.name = p.name AND r.source IS NULL AND r.status IS NULL)
   OR (r.source = $source AND (
        (r.status = 'candidate' AND (NOT p:Producer OR NOT p.name IN [item IN row.candidates | item.name]))
        OR (r.status = 'insufficient' AND (NOT p:ProducerDataStatus OR p.name <> '资料不足' OR size(row.candidates) > 0))
   ))
DELETE r
"""

MERGE_CANDIDATES = """
UNWIND $rows AS row
MATCH (d:Drug {name: row.drug})
UNWIND row.candidates AS item
MERGE (p:Producer {name: item.name})
MERGE (d)-[r:drugs_of {source: $source, status: 'candidate'}]->(p)
SET r.name = '药品厂商', r.source_details = item.details
"""

MERGE_INSUFFICIENT = """
UNWIND $rows AS row
WITH row WHERE size(row.candidates) = 0
MATCH (d:Drug {name: row.drug})
MERGE (p:ProducerDataStatus {name: '资料不足'})
MERGE (d)-[r:drugs_of {source: $source, status: 'insufficient'}]->(p)
SET r.name = '资料不足', r.source_details = row.details
"""

READ_SOURCE_RELATIONSHIPS = """
UNWIND $rows AS row
MATCH (d:Drug {name: row.drug})-[r:drugs_of]->(p)
WHERE r.source = $source
RETURN d.name AS drug, p.name AS value, r.status AS status, r.source_details AS details
"""


# 读取原始疾病数据，返回受同名占位影响的药品及可追溯到原文的厂商候选。
def load_producer_records(path: Path) -> list[dict]:
    drugs = set()
    details = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            disease = json.loads(line)
            drugs.update(disease.get("common_drug", ()))
            drugs.update(disease.get("recommand_drug", ()))
            details.update(disease.get("drug_detail", ()))

    # Reproduce the old import's join only to identify the affected drug names.
    targets = {
        display for detail in details
        if (display := detail.split("(", 1)[0]) in drugs
        and display == detail.rsplit("(", 1)[-1].replace(")", "")
    }
    raw_by_drug = defaultdict(set)
    candidates_by_drug = defaultdict(lambda: defaultdict(set))
    for detail in details:
        if not detail.endswith(")"):
            continue
        # Match against the complete known generic name, including any nested parentheses.
        for opening in re.finditer(r"\(", detail):
            drug = detail[opening.end():-1]
            if drug not in targets:
                continue
            raw_by_drug[drug].add(detail)
            display = detail[:opening.start()].strip()
            if display.endswith(drug):
                candidate = display.removesuffix(drug).strip()
                if COMPANY_SUFFIX.search(candidate):
                    candidates_by_drug[drug][candidate].add(detail)

    if not targets:
        raise ValueError("原始数据中未重现任何厂商同名占位关系。")
    return [
        {
            "drug": drug,
            "details": sorted(raw_by_drug[drug]),
            "candidates": [
                {"name": name, "details": sorted(raw)}
                for name, raw in sorted(candidates_by_drug[drug].items())
            ],
        }
        for drug in sorted(targets)
    ]


# 在指定 Neo4j 数据库执行修复事务，返回删除的旧关系条数。
def sync_producer_records(driver: Driver, database: str, rows: list[dict]) -> int:
    with driver.session(database=database) as session:
        return session.execute_write(_sync, rows)


# 清理受影响的旧关系，再写候选或缺资料标记。核对一致后返回删除条数，否则事务失败。
def _sync(tx: ManagedTransaction, rows: list[dict]) -> int:
    params = {"rows": rows, "source": SOURCE}
    missing_or_duplicate = tx.run("""
        UNWIND $rows AS row
        OPTIONAL MATCH (d:Drug {name: row.drug})
        WITH row, count(d) AS matches
        WHERE matches <> 1
        RETURN row.drug AS drug
        """, rows=rows).value("drug")
    if missing_or_duplicate:
        raise ValueError(f"药品节点缺失或同名重复，已取消同步：{', '.join(missing_or_duplicate)}")

    removed = tx.run(REMOVE_LEGACY, **params).consume().counters.relationships_deleted
    tx.run(MERGE_CANDIDATES, **params).consume()
    tx.run(MERGE_INSUFFICIENT, **params).consume()
    expected = sorted(
        (row["drug"], item["name"], status, item["details"])
        for row in rows
        for status, items in (
            ("candidate", row["candidates"]),
            ("insufficient", [] if row["candidates"] else [{"name": "资料不足", "details": row["details"]}]),
        )
        for item in items
    )
    actual = sorted(tuple(record.values()) for record in tx.run(READ_SOURCE_RELATIONSHIPS, **params))
    if actual != expected:
        raise ValueError("厂商关系或原始记录核对失败，已取消同步。")
    return removed
