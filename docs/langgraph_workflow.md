# 🤖 LangGraph 多智能体与 Qwen 集成方案

## 1. 工作流目标
- 将 GraphRAG 的检索、推理、评审流程结构化，保障可观察性与可恢复性。
- 使用本地 Ollama Qwen-7B（可加载 LoRA/QLoRA）处理所有生成任务。
- 输出答案 + 引用 + Neo4j 查询日志，满足 FastMCP 返回要求。

## 2. 状态模型
```mermaid
stateDiagram-v2
    [*] --> Router
    Router --> GraphRetriever
    Router --> VectorRetriever
    GraphRetriever --> Fusion
    VectorRetriever --> Fusion
    Fusion --> Synthesizer
    Synthesizer --> Critic
    Critic --> Recorder
    Critic --> Router : 需要补检索
    Recorder --> [*]
```
- **全局状态**：`GraphState`（Pydantic/BaseModel）
  - `query`: 用户输入
  - `context.graph_chunks`: Cypher 结果
  - `context.vector_chunks`: 向量检索结果
  - `answer`: 当前答案草稿
  - `references`: 引用（doc_id + chunk_id + page）
  - `logs`: 关键日志（LLM 调用 ID、Neo4j 查询、耗时）

## 3. 节点说明
1. `RouterAgent`
   - 作用：判定需要图谱检索、向量检索或两者。
   - 输入：用户 query + 历史对话。
   - 输出：`routing_decision`（`graph` / `vector` / `both`）。
2. `GraphRetriever`
   - 构造 GraphRAG Prompt，调用 Qwen 生成 Cypher，再由 Neo4j 执行。
   - 将结果写入 `context.graph_chunks`，附加查询日志。
3. `VectorRetriever`
   - 使用 `Neo4jVector` 或 `langchain_community.vectorstores.Neo4jVector`，检索向量相似段落。
4. `Fusion`
   - 对图谱/向量结果去重、排序，按置信度截断。
5. `Synthesizer`
   - 调用 Qwen 结合上下文生成答案草稿，附带引用标记（`[ref1]`）。
6. `Critic`
   - 审核答案完整性、引用是否覆盖所有论据。
   - 若发现缺漏，返回 `need_more_context=True`，路由回 `Router` 追加检索。
7. `Recorder`
   - 生成最终响应结构：答案、引用列表、元数据，写入 FastMCP 响应。

## 4. Qwen 集成
- 通过 `langchain_community.llms.ollama` 或自定义 `OllamaQwenLLM`，支持 `base_url`, `model`, `lora_adapter`。
- 统一 Prompt 模板：
  - Cypher 生成模板：强调实体类型与关系命名。
  - 答案模板：要求中文解释 + 英文引用标签。
- 在 LangGraph 节点中统一使用 `llm.bind(stop=...)` 控制输出格式。

## 5. 错误处理与检查点
- LangGraph `InterruptedTask`：对 LLM 超时/Neo4j 失败自动重试（指数退避）。
- `checkpointer`: 使用内存或 SQLite CheckpointStore，保证长对话可恢复。
- 每个节点写日志至 Langtrace（`trace_id`, `span_id`）。

## 6. 性能策略
- 并行执行 GraphRetriever 与 VectorRetriever（`RunnableParallel`），减少整体延迟。
- 对向量检索结果做 `max_docs=6`，图谱结果 `max_paths=5`。
- 拆分 Qwen prompt，避免上下文 > 8k tokens，必要时压缩摘要。

## 7. 任务清单
1. 在 `graphrag/langgraph/` 目录创建工程骨架（router.py、retrievers.py、synthesizer.py 等）。
2. 实现 `GraphState` Pydantic 模型与序列化工具。
3. 封装 `OllamaQwenLLM` 与可选 LoRA adapter 加载接口。
4. 接入 Langtrace（或 OpenTelemetry）记录每个节点的输入/输出与耗时。
5. 编写单元测试：模拟图谱/向量返回，验证路由与回退逻辑。
