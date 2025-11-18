"""最小可运行示例：构建并执行 LangGraph 工作流"""
import os
from graphrag.langgraph import build_graph_workflow, GraphState

# 可按需修改此处配置；未提供 supervisor 时自动跳过 GPT 监督节点
config = {
    "neo4j": {
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "password"),
        "vector_index": os.getenv("NEO4J_VECTOR_INDEX", "paper_vectors"),
        "graph_top_k": 5,
        "vector_top_k": 5,
    },
    "llm": {
        # 本地 Ollama Qwen 模型
        "model": os.getenv("OLLAMA_MODEL", "qwen-7b"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "temperature": float(os.getenv("OLLAMA_TEMP", "0.1")),
    },
    # 如无 OpenAI Key，可删除该字段或留空
    "supervisor": {
        "model": os.getenv("OPENAI_SUP_MODEL", ""),
        "temperature": 0.0,
    },
}

if __name__ == "__main__":
    workflow = build_graph_workflow(config)
    query = "Explain NV center optical interface mechanisms"
    state = GraphState(query=query)
    final_state = workflow.invoke(state)
    if isinstance(final_state, dict):
        answer = final_state.get("answer")
        logs = final_state.get("logs", [])
    else:
        answer = final_state.answer
        logs = final_state.logs

    print("=== Answer ===")
    print(answer)
    print("\n=== Logs ===")
    print("\n".join(logs))
