# ✅ 下一阶段任务与测试策略

## 1. 开发任务清单
1. **文本抽取脚本**：`scripts/extract_text.py`
   - 输入：`paper/` PDF，输出 `artifacts/cleaned/*.jsonl`。
   - 需要集成 OCR、编码修复、并发控制。
2. **Ingest Orchestrator**：`scripts/run_ingest.py`
   - 串联清理、分块、实体/关系抽取、嵌入。
   - 支持 CLI 参数（源目录、批量、是否跳过某阶段）。
3. **Neo4j Loader**：`scripts/neo4j_loader.py`
   - 创建/更新节点、关系、向量索引。
   - 包含幂等写入与统计校验。
4. **LangGraph 目录**：`graphrag/langgraph/`
   - 建立 Router、Retriever、Synthesizer、Critic、Recorder 模块。
   - 实现 `GraphState` 数据结构与检查点。
5. **Ollama Qwen 适配**：`graphrag/llm/ollama_qwen.py`
   - 包含 LoRA adapter 加载、超时控制、日志。
6. **FastMCP 服务**：`fastmcp/server.py`
   - 实现 `/ask`, `/ingest`, `/status` handler。
   - 整合 LangGraph 工作流与 ingest 任务队列。
7. **配置与示例**：
   - `configs/local.yaml`：集中管理路径、Neo4j、LLM、FastMCP 参数。
   - 更新 `README.md` 指引本地部署步骤。

## 2. 测试与验证策略
- **单元测试**
  - `tests/test_extract_text.py`：对示例 PDF 断言段落数。
  - `tests/test_entity_pipeline.py`：Mock LLM 输出，验证实体 schema。
  - `tests/test_langgraph_router.py`：确保路由逻辑满足不同 query 场景。
- **集成测试**
  - `tests/test_fastmcp_endpoints.py`：使用 `httpx.AsyncClient` 调用 `/ask` `/status`。
  - `tests/test_neo4j_loader.py`：在临时 Neo4j 容器执行导入，验证节点/关系数量。
- **性能测试**
  - 基准脚本 `scripts/bench_qa.py`，统计单轮延迟、显存占用。
  - Ingest 吞吐脚本，记录每分钟 chunk 产出。
- **监控验证**
  - Langtrace 演练：确认 trace 能展示 Router→Retriever→Synthesizer 链路。

## 3. 交付节奏建议
- P1：完成数据流水线脚本 + 单测。
- P2：完成 LangGraph 工作流 + Qwen 适配。
- P3：完成 FastMCP 封装 + 集成测试。
- 每阶段结束更新 `docs/system_overview.md` 与 `CHANGELOG.md`。

## 4. 风险与缓解
- **LLM 性能不足**：预留切换 Qwen 14B 或外接云端的接口。
- **Neo4j 向量索引容量**：提前规划维度与磁盘，必要时分库。
- **FastMCP 并发压力**：引入队列与速率限制，避免 GPU 过载。
