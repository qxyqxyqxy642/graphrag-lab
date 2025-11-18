from fastmcp import FastMCP
import os
from graphrag.langgraph import build_graph_workflow, GraphState

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "graph123")
NEO4J_VECTOR_INDEX = os.getenv("NEO4J_VECTOR_INDEX", "paper_text_units_index")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

config = {
    "neo4j": {
        "uri": NEO4J_URI,
        "user": NEO4J_USER,
        "password": NEO4J_PASSWORD,
        "vector_index": NEO4J_VECTOR_INDEX,
    },
    "llm": {
        "model": OLLAMA_MODEL,
        "base_url": OLLAMA_BASE_URL,
        "temperature": 0.1,
    },
}

workflow = build_graph_workflow(config)
app = FastMCP(name="chat_graph_server")

@app.tool()
def chat_graph(query: str, session_id: str | None = None):
    state = GraphState(query=query)
    result = workflow.invoke(state)
    answer = result["answer"] if isinstance(result, dict) else result.answer
    logs = result["logs"] if isinstance(result, dict) else result.logs
    return {"answer": answer, "logs": logs}

mcp = app
