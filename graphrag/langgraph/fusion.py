"""融合节点：整合图谱与向量上下文。"""
from typing import List

from .state import GraphState, ContextChunk


def fuse_context(state: GraphState, max_total: int = 8) -> GraphState:
    """按简单规则融合上下文片段。"""

    combined: List[ContextChunk] = []
    seen = set()

    def add_chunks(chunks: List[ContextChunk]):
        for chunk in chunks:
            key = (chunk.source, chunk.content)
            if key in seen:
                continue
            seen.add(key)
            combined.append(chunk)
            if len(combined) >= max_total:
                break

    add_chunks(state.context_graph)
    if len(combined) < max_total:
        add_chunks(state.context_vector)

    state.fused_context = combined
    state.logs.append(f"Fusion 汇总 {len(combined)} 条上下文")
    return state
