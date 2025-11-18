# 🌐 FastMCP 接口设计

## 1. 目标
- 通过 FastMCP HTTP Handler 将本地 LangGraph+GraphRAG 系统暴露给 IDE / 其他代理。
- 提供统一认证、速率限制、日志与健康检查能力。

## 2. 端点概览
| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/ask` | 运行 LangGraph 工作流，返回答案与引用 |
| `POST` | `/ingest` | 触发数据摄取流水线（可选择全量/增量）|
| `GET` | `/status` | 返回 Neo4j、LLM、GPU、队列健康状态 |
| `GET` | `/logs/{trace_id}` | 查询特定任务的追踪信息（可选）|

## 3. `/ask` 契约
### 请求体
```json
{
  "query": "Explain how color centers enable room-temperature quantum networks",
  "history": [],
  "options": {
    "language": "zh",
    "max_latency": 60,
    "require_citations": true
  }
}
```
- `history`：可选对话数组。
- `options.language`：输出语言（默认中文）。
- `max_latency`：秒，超时则中断流程。

### 响应体
```json
{
  "answer": "...",
  "citations": [
    {"id": "science.adh4920", "chunk_id": "chunk-0123", "page": 3}
  ],
  "graph": {
    "cypher": "MATCH ...",
    "records": 4
  },
  "latency_ms": 24123,
  "trace_id": "tr_abc",
  "metadata": {"router_path": "graph+vector", "model": "qwen:7b"}
}
```
- `citations`：与 LangGraph `Recorder` 输出保持一致。
- `graph`：可选，便于调试。

## 4. `/ingest` 契约
### 请求体
```json
{
  "mode": "incremental",
  "source_dir": "paper",
  "filters": {"since": "2024-01-01"}
}
```
- `mode`: `full` / `incremental`。
- `source_dir`: 默认 `paper`。

### 响应体
```json
{
  "status": "running",
  "job_id": "ingest_20241112_001",
  "summary": {
    "files": 120,
    "chunks": 8420
  }
}
```
- 可异步执行，FastMCP 返回 job_id，后续通过 `/logs/{trace_id}` 轮询。

## 5. `/status`
- 返回当前依赖状态：
```json
{
  "neo4j": {"status": "ok", "latency_ms": 35},
  "ollama": {"status": "ok", "model": "qwen:7b"},
  "gpu": {"name": "RTX 5090", "memory_used": "9G/24G"},
  "ingest_queue": {"pending": 0}
}
```

## 6. 实现要点
1. 基于 FastMCP `App`，注册上述 Handler，使用 `asyncio` 搭配 LangGraph Runnable。
2. 鉴权：简易 Bearer Token 或本地白名单。
3. 日志：每次调用写入 `logs/fastmcp.log`，并同步 trace_id。
4. 错误处理：统一错误码（如 `ERR_NEO4J_DOWN`, `ERR_TIMEOUT`）。
5. 并发控制：`/ask` 并发 ≤3（可配置），保证 GPU 负载可控。

## 7. 下一步开发任务
- 创建 `fastmcp/server.py`，内含 `create_app()` 和 handler 实现。
- 定义 `schemas.py`（Pydantic）匹配上述请求/响应结构。
- 编写集成测试：使用 `httpx.AsyncClient` 对 `/ask` `/status` 进行回归。
- 将 FastMCP 服务启动脚本加入 `Makefile` 或 `scripts/run_fastmcp.sh`。
