import asyncio
import os
from typing import Optional

import uvicorn
from fastapi import FastAPI
from modelcontextprotocol.server import MCPServer
from modelcontextprotocol.types import Tool, ToolCallRequestBody

from graphrag.langgraph import build_graph_workflow, GraphState

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "neo4j")
NEO4J_VECTOR_INDEX = os.environ.get("NEO4J_VECTOR_INDEX", "paper_text_units_index")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen:7b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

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
app = FastAPI()
server = MCPServer("chat_graph")


@server.tool()
async def chat_graph(query: str, session_id: Optional[str] = None):
    state = GraphState(query=query)
    result = workflow.invoke(state)
    answer = result["answer"] if isinstance(result, dict) else result.answer
    logs = result["logs"] if isinstance(result, dict) else result.logs
    return {"answer": answer, "logs": logs}


app.mount("/mcp", server.fastapi_app)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8081)
