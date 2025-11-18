# LangGraph 集成用法概要

## 运行前准备
- Neo4j: 已加载 GraphRAG 的实体/关系与向量索引。
- Ollama: 已拉取本地 `qwen-7b`（或其他 Qwen）模型，端口 11434。
- OpenAI/GPT API: 用于监督节点（可选）。未配置则会跳过 Supervisor 节点。

## 快速示例（可直接运行 examples/run_langgraph.py）
```python
from graphrag.langgraph import build_graph_workflow, GraphState

config = {
    "neo4j": {
        "uri": "bolt://localhost:7687",
        "user": "neo4j",
        "password": "your_password",
        "vector_index": "paper_vectors",
    },
    "llm": {
        "model": "qwen-7b",
        "base_url": "http://localhost:11434",
        "temperature": 0.1,
    },
    # 若无 OpenAI Key，可删除 supervisor 配置，系统会跳过该节点
    "supervisor": {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
    },
}
workflow = build_graph_workflow(config)

state = GraphState(query="解释 NV 中心与光子接口的关键机制是什么？")
final_state = workflow.invoke(state)
print(final_state.answer)
print("logs:\n", "\n".join(final_state.logs))
```

运行方式：
```bash
cd /home/agent/Documents/graphrag
python examples/run_langgraph.py
```

## 组件说明
- `GraphRetriever`: 简易 Cypher 检索，按 name 模糊匹配邻边（可替换为 LLM 生成 Cypher）。
- `VectorRetriever`: 依赖 Neo4j 向量索引；默认 BGE 嵌入或通过环境变量 `EMB_MODEL` 指定。
- `Router`: 关键词路由，返回 graph/vector/both。
- `Fusion`: 去重合并上下文。
- `Synthesizer/Critic`: 用 Qwen 生成答案并自检；自检不通过会回路由补检索。
- `Supervisor`: 外部 GPT 做最终审阅并写日志，可关闭（在 config 里移除 supervisor 即可）。

## TODO / 可改进
- GraphRetriever 换成 "LLM 生成 Cypher -> Neo4j" 真·GraphRAG 方案。
- 增加 LangGraph checkpointer（SQLite/Redis）供长对话恢复。
- 增加单元测试与端到端脚本。
```
