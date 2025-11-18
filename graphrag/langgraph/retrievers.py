"""图检索与向量检索节点实现。"""
from typing import List
import os
from neo4j import GraphDatabase
from langchain_community.vectorstores.neo4j_vector import Neo4jVector
from langchain_community.embeddings import HuggingFaceEmbeddings

from .state import GraphState, ContextChunk


class GraphRetriever:
    """基于 Neo4j 的简易图谱检索。

    当前实现：按实体 name/alias 模糊匹配，抓取邻接关系。
    可根据需要替换为 LLM 生成 Cypher 后执行的方案。
    """

    def __init__(self, uri: str, user: str, password: str, top_k: int = 5):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.top_k = top_k

    def __call__(self, state: GraphState) -> GraphState:
        query = state.query
        cypher = (
            "MATCH (n:Entity) "
            "WHERE any(w IN split(toLower($q), ' ') WHERE toLower(coalesce(n.title,'')) CONTAINS w) "
            "   OR toLower(coalesce(n.description,'')) CONTAINS toLower($q) "
            "OPTIONAL MATCH (n)-[r]-(m:Entity) "
            "RETURN n, collect(r)[0] AS r, collect(m)[0] AS m "
            "LIMIT $k"
        )
        with self.driver.session() as session:
            rows = session.run(cypher, q=query, k=self.top_k)
            chunks: List[ContextChunk] = []
            for row in rows:
                n = row["n"]
                r = row["r"]
                m = row["m"]
                lhs = n.get("title") or n.get("id")
                rhs = (m.get("title") if m else None) or (m.get("id") if m else "")
                rel = r.type if r else "RELATED"
                text = f"{lhs} -[{rel}]-> {rhs}"
                meta = {
                    "lhs": dict(n),
                    "rhs": dict(m) if m else None,
                    "rel_type": r.type if r else None,
                }
                chunks.append(
                    ContextChunk(source="graph", content=text, score=None, metadata=meta)
                )
        state.context_graph = chunks
        state.logs.append(f"GraphRetriever 返回 {len(chunks)} 条图谱片段")
        return state


class VectorRetriever:
    """基于 Neo4j 向量索引的检索节点。

    需要提前在 Neo4j 建好向量索引，或者替换为其他向量库实现。
    """

    def __init__(self, uri: str, user: str, password: str, index_name: str, top_k: int = 5):
        self.uri = uri
        self.user = user
        self.password = password
        self.index_name = index_name
        self.top_k = top_k
        # 默认用开源中文嵌入模型，可按需替换
        self.embedder = HuggingFaceEmbeddings(model_name=os.getenv("EMB_MODEL", "BAAI/bge-large-zh-v1.5"))

    def __call__(self, state: GraphState) -> GraphState:
        if self.top_k <= 0:
            state.context_vector = []
            state.logs.append("VectorRetriever 跳过（top_k<=0）")
            return state

        store = Neo4jVector.from_existing_index(
            embedding=self.embedder,
            url=self.uri,
            username=self.user,
            password=self.password,
            index_name=self.index_name,
        )
        docs = store.similarity_search(state.query, k=self.top_k)
        chunks: List[ContextChunk] = []
        for d in docs:
            chunks.append(
                ContextChunk(
                    source="vector",
                    content=d.page_content,
                    score=d.metadata.get("score"),
                    metadata=d.metadata,
                )
            )
        state.context_vector = chunks
        state.logs.append(f"VectorRetriever 返回 {len(chunks)} 条向量片段")
        return state
