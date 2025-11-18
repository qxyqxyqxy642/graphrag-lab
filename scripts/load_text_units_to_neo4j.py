"""将 text_units.parquet 写入 Neo4j 并建立向量索引"""
import os
from math import ceil
from typing import Any, List

import pandas as pd
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "neo4j")
BATCH_SIZE = int(os.environ.get("NEO4J_BATCH_SIZE", "32"))
TEXT_UNITS_PATH = os.environ.get(
    "TEXT_UNITS_PATH", "projects/paper_demo/output/text_units.parquet"
)
EMB_MODEL = os.environ.get("EMB_MODEL", "BAAI/bge-large-zh-v1.5")
VECTOR_INDEX = os.environ.get("NEO4J_VECTOR_INDEX", "paper_text_units_index")


def _chunk(df: pd.DataFrame, size: int):
    total = len(df)
    for start in range(0, total, size):
        yield df.iloc[start : start + size]


def _normalize(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return value


def upsert_text_units(tx, rows):
    tx.run(
        """
        UNWIND $rows AS row
        MERGE (t:TextUnit {id: row.id})
        SET t.text = row.text,
            t.document_ids = row.document_ids,
            t.entity_ids = row.entity_ids,
            t.relationship_ids = row.relationship_ids,
            t.embedding = row.embedding
        """,
        rows=rows,
    )


def ensure_vector_index(session, dim: int):
    session.run(
        f"""
        CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS
        FOR (t:TextUnit) ON (t.embedding)
        OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}
        """
    )


def main():
    df = pd.read_parquet(TEXT_UNITS_PATH)
    print(f"加载 {len(df)} 条 text_units")
    model = SentenceTransformer(EMB_MODEL, device="cpu")
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    embedding_dim = None
    try:
        with driver.session() as session:
            for chunk in tqdm(_chunk(df, BATCH_SIZE), total=ceil(len(df) / BATCH_SIZE)):
                texts = chunk["text"].tolist()
                embs = model.encode(texts, normalize_embeddings=True)
                if embedding_dim is None:
                    embedding_dim = len(embs[0])
                rows = []
                for row, emb in zip(chunk.itertuples(index=False), embs):
                    rows.append(
                        {
                            "id": row.id,
                            "text": row.text,
                            "document_ids": _normalize(row.document_ids),
                            "entity_ids": _normalize(row.entity_ids),
                            "relationship_ids": _normalize(row.relationship_ids),
                            "embedding": emb.tolist() if hasattr(emb, "tolist") else list(emb),
                        }
                    )
                session.execute_write(upsert_text_units, rows)
            ensure_vector_index(session, embedding_dim or model.get_sentence_embedding_dimension())
    finally:
        driver.close()
    print("写入完成")


if __name__ == "__main__":
    main()
