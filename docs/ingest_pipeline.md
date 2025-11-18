# 📚 数据摄取与图谱管线规划

## 1. 数据来源
- 主要输入：`paper/` 目录下 ~500 篇英文 PDF（学术论文 + 实验记录）。
- 后续可能追加实验日志（Markdown/CSV），需预留可插拔 parser。
- 元数据：文件名、发表期刊、作者、年份、主题标签、实验设置等。

## 2. 流水线阶段
1. **采集 (collect)**
   - 使用 `pipelines/ingest/loaders/pdf_loader.py` 或自定义 loader。
   - 输出原始文本、页面号、段落边界、基础元数据。
2. **预处理 (preprocess)**
   - 正则清理（去除参考文献编号、页眉页脚）。
   - 统一单位/符号，保留 LaTeX 公式占位符，写入 `clean_text` 字段。
3. **分块 (chunk)**
   - 依据章节/小节标题进行层级分块，默认 800 tokens，重叠 200。
   - 生成 `chunk_id`, `section_path`, `token_count`。
4. **实体抽取 (entity extract)**
   - 基于 GraphRAG `entity_extract` 模块；Prompt 中加入学术实体 schema：`Concept`, `Method`, `Material`, `Metric`, `Dataset`, `Person`, `Institution`。
   - 输出实体 JSONL，并记录来源 chunk。
5. **关系抽取 (relationship extract)**
   - 对实体对进行关联（如 `METHOD_USES_DATASET`、`METHOD_IMPROVES_METRIC`）。
   - 采用 LangChain GraphRAG 的关系模板，限制每 chunk 上限以控制成本。
6. **摘要/主题 (summarize)**
   - 生成 chunk-level 摘要与关键词，为后续路由与过滤使用。
7. **嵌入计算 (embed)**
   - 选择本地 embedding 模型（BGE-large-zh/EN、Instructor 等）在 GPU 上批量计算。
   - 输出向量并写入 Parquet/JSON，后续导入 Neo4j 向量索引。
8. **导入 Neo4j (ingest_to_neo4j)**
   - 通过 `neo4j-admin database import`（首次）或 `apoc.periodic.iterate`（增量）导入。
   - 同步写入属性图 + 向量索引：`CALL db.index.vector.createNodeIndex('Chunk', 'embedding', 1536, 'cosine')`。
9. **校验与监控 (validate)**
   - 统计文件数、chunk 数、实体/关系计数与失败日志。
   - 生成日报 JSON（成功率、平均 tokens、异常文件）。

## 3. 目录与产物
```
paper/                         # 原始 PDF
artifacts/
  cleaned/                     # 清洗后文本 JSONL
  chunks/                      # chunk 数据（含摘要）
  entities/
  relationships/
  embeddings/
  reports/ingest_report.json   # 统计报告
```

## 4. 关键脚本改造
- `pipelines/ingest/config.yaml`：新增 PDF 根目录、Neo4j 连接、Ollama LLM、embedding 模型配置。
- `pipelines/ingest/loaders`：增加 `pdfminer`/`pymupdf` 混合解析，支持批量 OCR。
- `pipelines/ingest/entity_extract.py`：调整 prompt、限定实体类型、输出中文注释。
- `pipelines/ingest/relationship_extract.py`：增加关系 schema、置信度阈值、冲突合并策略。
- `scripts/neo4j_loader.py`（新建）：读取 artifacts JSONL，批量写入 Neo4j。
- `tests/test_ingest_pipeline.py`：模拟 2 篇 PDF，回归 chunk/实体数量，保证 60s 以内。

## 5. 性能与鲁棒性
- 批量大小：LLM 抽取并发 ≤4，避免占满 VRAM；嵌入批量 32。
- 失败重试：对 OCR/LLM 抽取添加最多 3 次重试，记录失败文件。
- 校验：导入后执行 `MATCH (c:Chunk) RETURN count(c)` 与原始 chunk 数对比，偏差 <1%。

## 6. 后续任务
1. 编写 `scripts/extract_text.py`（调用 pymupdf + tesseract）并输出 `cleaned` 数据。
2. 实现 `scripts/run_ingest.py`，串联上述阶段并支持 CLI 参数（源目录、批大小、是否重跑）。
3. 起草 `tests/data/sample_pdf/` 及对应金标准 JSON，方便 CI。
