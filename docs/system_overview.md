# 🎯 本地 GraphRAG + LangGraph + FastMCP 系统蓝图

## 1. 项目背景
- 个人学习性质项目，目标是在本地 RTX 5090 GPU 上构建可运行的学术智能体系统。
- 系统需支持科研文献问答、多智能体协作、知识提炼与记录。
- 所有实现、注释与文档均需中文，保证可读性与可维护性。

## 2. 目标与范围
- ✅ 集成本地 GraphRAG（Neo4j 图谱 + 向量索引）提供知识检索与关系推理。
- ✅ 使用 LangChain / LangGraph 构建多智能体协作流程（路由、检索、综合、评审）。
- ✅ 以 Ollama 下载的 Qwen-7B 模型为核心 LLM，可加载 LoRA/QLoRA 适配权重。
- ✅ 暴露 FastMCP (HTTP) 接口，供外部 AI 软件调用（/ask、/ingest、/status 等）。
- ✅ 数据来源：约 500 篇英文文学术 PDF + 实验记录文档，需全量 ingest。
- ✅ 运行环境：本地 `graphrag` Conda 环境 + Neo4j 数据库实例。

## 3. 关键组件
1. **数据摄取链**：PDF 提取 → 分块 → 实体/关系抽取 → 嵌入计算 → 导入 Neo4j。
2. **图谱与向量存储**：Neo4j 属性图 + 向量索引（`Neo4jVector` 或 GDS 索引）。
3. **推理编排**：LangGraph 描述多智能体（Router、GraphRetriever、VectorRetriever、Synthesizer、Critic、Recorder）。
4. **LLM 层**：Ollama Qwen-7B，支持加载 LoRA/QLoRA Adapter，用于生成 Cypher、解释和总结。
5. **控制接口**：FastMCP HTTP 服务，统一请求、鉴权、流控与日志。
6. **观测与监控**：Langtrace / 日志堆栈跟踪链路性能（Neo4j 查询、LLM 调用、Agent 状态）。

## 4. 实施阶段
| 阶段 | 内容 | 产出 |
| --- | --- | --- |
| P1 | 环境体检与依赖安装 | 环境记录、GPU/Neo4j/LLM 可用性报告 |
| P2 | 数据摄取流水线 | `pipelines/ingest` 扩展模块、数据校验脚本 |
| P3 | Neo4j GraphRAG 适配 | 图谱 schema、向量索引、Cypher Prompt 模板 |
| P4 | LangGraph 工作流 | 多 Agent 状态机、检查点、错误恢复逻辑 |
| P5 | Qwen 7B + LoRA | Ollama 客户端、推理配置、LoRA 加载器 |
| P6 | FastMCP 封装 | HTTP handler、端点契约、监控埋点 |
| P7 | 测试与评估 | QA 基准脚本、性能指标、回归测试 |

## 5. 成功指标
- 单轮问答（检索+推理）在 60 秒内完成；显存 < 16GB。
- 回答包含引用（论文 ID + 段落），引用命中率 ≥ 80%。
- Neo4j 中实体、关系、嵌入数量与原始数据对齐（偏差 < 1%）。
- FastMCP 接口具备日志、错误码与健康检查。

## 6. 依赖与配置
- Neo4j ≥ 5.16，启用 APOC、向量索引。
- Python 3.10+、Poetry/uv/conda 任一，推荐 `conda env create -n graphrag`。
- Langchain、LangGraph、langchain-neo4j、FastMCP SDK、Langtrace。
- Ollama（Qwen 7B 权重 + LoRA adapter 文件）。
- GPU 驱动 + CUDA 兼容 (RTX 5090)。

## 7. 下一步
1. 细化数据摄取与图谱管线（实体 schema、关系类型、嵌入模型选择）。
2. 设计 LangGraph 状态机与 Prompt 结构，确保与 GraphRAG 输出契合。
3. 规划 FastMCP 端点和部署方式，定义认证与速率限制。
