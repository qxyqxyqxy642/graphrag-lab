"""简单的路由决策节点。"""
from .state import GraphState


GRAPH_HINTS = ["关系", "图谱", "节点", "边", "link", "cypher"]
VECTOR_HINTS = ["全文", "段落", "embedding", "相似", "向量"]


def route(state: GraphState) -> str:
    """根据查询内容给出路由决策。

    返回值："graph" / "vector" / "both"
    """
    q = state.query.lower()
    graph_score = sum(1 for h in GRAPH_HINTS if h in q)
    vector_score = sum(1 for h in VECTOR_HINTS if h in q)

    if graph_score > 0 and vector_score == 0:
        decision = "graph"
    elif vector_score > 0 and graph_score == 0:
        decision = "vector"
    else:
        decision = "both"

    state.logs.append(f"Router 决策: {decision}")
    return decision
