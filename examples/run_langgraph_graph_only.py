"""图检索快速验证：用英文关键词直接命中图谱"""
import os
from graphrag.langgraph import build_graph_workflow, GraphState

config = {
    "neo4j": {
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "neo4j"),
        "vector_index": os.getenv("NEO4J_VECTOR_INDEX", "paper_text_units_index"),
        "graph_top_k": 5,
        "vector_top_k": 0,  # 关闭向量检索以观察纯图结果
    },
    "llm": {
        "model": os.getenv("OLLAMA_MODEL", "qwen:7b"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "temperature": 0.1,
    },
    # 不用 supervisor
}

if __name__ == "__main__":
    workflow = build_graph_workflow(config)
    query = "NV center coupling"  # 英文关键词，便于图检索命中 Entity.title
    state = GraphState(query=query)
    final_state = workflow.invoke(state)
    answer = final_state["answer"] if isinstance(final_state, dict) else final_state.answer
    logs = final_state["logs"] if isinstance(final_state, dict) else final_state.logs
    print("=== Answer ===")
    print(answer)
    print("\n=== Logs ===")
    print("\n".join(logs))
