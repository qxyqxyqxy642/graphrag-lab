"""将 GraphRAG 导出的实体与关系写入 Neo4j。"""

import os
from math import ceil
from typing import Any

import pandas as pd
import numpy as np
from pandas.api.types import is_scalar
from neo4j import GraphDatabase
from tqdm import tqdm

# 默认连接信息可通过环境变量覆盖
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "neo4j")
BATCH_SIZE = int(os.environ.get("NEO4J_BATCH_SIZE", "100"))

BASE_DIR = os.environ.get(
    "GRAPHRAG_PROJECT_ROOT", "projects/paper_demo/output"
)  # 可按需修改
ENTITIES_PATH = os.path.join(BASE_DIR, "entities.parquet")
RELATIONSHIPS_PATH = os.path.join(BASE_DIR, "relationships.parquet")


def _chunk(df: pd.DataFrame, size: int):
    """按批量大小拆分数据帧。"""
    total = len(df)
    for start in range(0, total, size):
        yield df.iloc[start : start + size]


def _normalize(value: Any) -> Any:
    """确保可序列化（pandas 中的 nan/list 等）。"""
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    if isinstance(value, np.ndarray):
        return [str(item) for item in value.tolist()]
    if value is None:
        return None
    if is_scalar(value) and pd.isna(value):
        return None
    return value


def upsert_entities(tx, rows):
    tx.run(
        """
        UNWIND $rows AS row
        MERGE (e:Entity {id: row.id})
        SET e.title = row.title,
            e.type = row.type,
            e.description = row.description,
            e.frequency = row.frequency,
            e.text_unit_ids = row.text_unit_ids,
            e.degree = row.degree,
            e.position = CASE
                WHEN row.x IS NULL OR row.y IS NULL THEN e.position
                ELSE point({x: toFloat(row.x), y: toFloat(row.y)})
            END
        """,
        rows=rows,
    )


def upsert_relationships(tx, rows):
    tx.run(
        """
        UNWIND $rows AS row
        MERGE (s:Entity {id: row.source})
        MERGE (t:Entity {id: row.target})
        MERGE (s)-[r:RELATED_TO {id: row.id}]->(t)
        SET r.description = row.description,
            r.weight = row.weight,
            r.combined_degree = row.combined_degree,
            r.text_unit_ids = row.text_unit_ids
        """,
        rows=rows,
    )


def main() -> None:
    entities = pd.read_parquet(ENTITIES_PATH)
    relationships = pd.read_parquet(RELATIONSHIPS_PATH)

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    try:
        with driver.session() as session:
            print(f"写入实体 {len(entities)} 个……")
            for chunk in tqdm(_chunk(entities, BATCH_SIZE), total=ceil(len(entities)/BATCH_SIZE)):
                rows = [
                    {
                        "id": row.id,
                        "title": row.title,
                        "type": row.type,
                        "description": _normalize(row.description),
                        "frequency": int(row.frequency) if not pd.isna(row.frequency) else None,
                        "text_unit_ids": _normalize(row.text_unit_ids),
                        "degree": int(row.degree) if not pd.isna(row.degree) else None,
                        "x": float(row.x) if not pd.isna(row.x) else None,
                        "y": float(row.y) if not pd.isna(row.y) else None,
                    }
                    for row in chunk.itertuples(index=False)
                ]
                session.execute_write(upsert_entities, rows)

            print(f"写入关系 {len(relationships)} 条……")
            for chunk in tqdm(_chunk(relationships, BATCH_SIZE), total=ceil(len(relationships)/BATCH_SIZE)):
                rows = [
                    {
                        "id": row.id,
                        "source": row.source,
                        "target": row.target,
                        "description": _normalize(row.description),
                        "weight": float(row.weight) if not pd.isna(row.weight) else None,
                        "combined_degree": float(row.combined_degree) if not pd.isna(row.combined_degree) else None,
                        "text_unit_ids": _normalize(row.text_unit_ids),
                    }
                    for row in chunk.itertuples(index=False)
                ]
                session.execute_write(upsert_relationships, rows)
    finally:
        driver.close()


if __name__ == "__main__":
    main()
