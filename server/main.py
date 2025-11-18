"""FastAPI 封装 LangGraph，为 MCP/HTTP 调用提供入口"""
import os
from fastapi import FastAPI
from pydantic import BaseModel

from graphrag.langgraph import build_graph_workflow, GraphState
from langgraph.checkpoint.memory import MemorySaver


# 读取环境变量配置
config = {
    "neo4j": {
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "neo4j"),
        "vector_index": os.getenv("NEO4J_VECTOR_INDEX", "paper_text_units_index"),
        "graph_top_k": int(os.getenv("GRAPH_TOP_K", "5")),
        "vector_top_k": int(os.getenv("VECTOR_TOP_K", "5")),
    },
    "llm": {
        "model": os.getenv("OLLAMA_MODEL", "qwen:7b"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "temperature": float(os.getenv("OLLAMA_TEMP", "0.1")),
    },
}

# LangGraph 工作流与内存型 checkpointer（可替换为 SQLite/Redis）
checkpointer = MemorySaver()
workflow = build_graph_workflow(config)


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None
    metadata: dict | None = None


app = FastAPI()


@app.post("/chat")
async def chat(req: ChatRequest):
    state = GraphState(query=req.query)
    result = workflow.invoke(
        state,
        config={
            "recursion_limit": 40,
            "checkpoint_id": req.session_id,
            "checkpointer": checkpointer,
        },
    )
    answer = result["answer"] if isinstance(result, dict) else result.answer
    logs = result["logs"] if isinstance(result, dict) else result.logs
    return {"session_id": req.session_id, "answer": answer, "logs": logs}


@app.get("/health")
async def health():
    return {"status": "ok"}

