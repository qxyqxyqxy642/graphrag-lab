# LangGraph 工作流封装为 MCP/HTTP 服务的思路

## 总体思路
- 将现有 `build_graph_workflow` 构建的 LangGraph 流程封装成一个长驻的服务（建议 FastAPI）。
- 对外暴露一个 /chat 或 /answer_question 接口，输入用户 query，可选传入历史对话/会话 ID，内部调用 workflow，并带上 LangGraph 的 checkpointer 以实现会话恢复。
- MCP 调用方（n8n/Dify/Coze 等）仅需通过 HTTP/JSON 调用以上接口即可。

## 路由与会话
- 使用会话 ID（`session_id`）作为 LangGraph checkpointer 的 key（可用 SQLite/Redis/内存，根据需求选持久化程度）。
- 每次请求可指定 `session_id`，无则新建；返回中附带 `session_id` 便于多轮续谈。

## 依赖
- FastAPI + Uvicorn
- LangGraph（已安装）
- Neo4j 驱动 + sentence-transformers + langchain_ollama / langchain_huggingface（建议后续迁移以消除 deprecation 警告）

## 目录和文件示例
- `server/main.py`：FastAPI 入口，初始化 workflow、checkpointer、依赖注入。
- `.env` 或环境变量：`NEO4J_URI/USER/PASSWORD/NEO4J_VECTOR_INDEX/OLLAMA_MODEL/OLLAMA_BASE_URL`。

## API 设计示例
- **POST /chat**
  - 请求体：
    ```json
    {
      "query": "解释 NV center 光子接口？",
      "session_id": "optional-string",
      "metadata": {"user": "alice"}
    }
    ```
  - 响应：
    ```json
    {
      "session_id": "...",
      "answer": "...",
      "logs": ["Router...", "GraphRetriever..."],
      "context": {
        "graph": [...],
        "vector": [...]
      }
    }
    ```

## 代码骨架（简化示例）
```python
# server/main.py
import os
from fastapi import FastAPI
from pydantic import BaseModel
from graphrag.langgraph import build_graph_workflow, GraphState
from langgraph.checkpoint.sqlite import SqliteSaver

app = FastAPI()

config = {
    "neo4j": {
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", "neo4j"),
        "vector_index": os.getenv("NEO4J_VECTOR_INDEX", "paper_text_units_index"),
        "graph_top_k": 5,
        "vector_top_k": 5,
    },
    "llm": {
        "model": os.getenv("OLLAMA_MODEL", "qwen:7b"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        "temperature": 0.1,
    },
}

checkpointer = SqliteSaver(path="./mcp_checkpoints.sqlite")
workflow = build_graph_workflow(config)

class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None
    metadata: dict | None = None

@app.post("/chat")
async def chat(req: ChatRequest):
    state = GraphState(query=req.query)
    # LangGraph invoke with checkpointer
    result = workflow.invoke(state, config={"recursion_limit": 40, "checkpoint_id": req.session_id or None, "checkpointer": checkpointer})
    ans = result["answer"] if isinstance(result, dict) else result.answer
    logs = result["logs"] if isinstance(result, dict) else result.logs
    return {"session_id": req.session_id, "answer": ans, "logs": logs}
```

## MCP 集成
- MCP 侧只需配置一个 HTTP Agent/Tool 指向 `POST /chat`。
- 若需要长对话，把返回的 `session_id` 存起来，下次请求带上即可。

## 可选增强
- 增加鉴权（API Key / JWT）。
- 在响应中附带 `graph_chunks` / `vector_chunks` 便于前端可视化引用。
- 将日志写到观察性平台（LangSmith / OpenTelemetry）。
- 增加一个系统提示路由，允许客户端切换“只图检索 / 只向量 / both”。
