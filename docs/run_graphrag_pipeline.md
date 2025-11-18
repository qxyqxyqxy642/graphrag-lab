# 📘 graphrag 环境运行手册

以下流程均在 *conda 环境 `graphrag`* 中执行，重现“PDF→GraphRAG 索引→查询”全链路。命令示例默认工作目录为 `/home/agent/Documents/graphrag`。

## 1. 环境与依赖
```bash
# 激活环境并安装项目（可重复执行保证依赖最新）
source ~/miniconda3/etc/profile.d/conda.sh
conda activate graphrag
pip install -e .
```
- 关键依赖：graphrag、litellm、lancedb、pyarrow、spacy 等会随 `pip install -e .` 自动装好。

## 2. 数据准备（PDF → TXT）
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate graphrag
for pdf in paper/*.pdf; do
  base=$(basename "$pdf")
  pdftotext "$pdf" "projects/paper_demo/input/${base%.pdf}.txt"
done
```
- 输出：`projects/paper_demo/input/*.txt`（与 `paper/` 中 8 个 PDF 一一对应）。
- 命令运行时可能出现 `Syntax Warning: Invalid Font Weight`，属 pdftotext 的字体提示，不影响结果。

## 3. 模型配置
- `.env`：`projects/paper_demo/.env` 内设 `GRAPHRAG_API_KEY=ollama`。
- `settings.yaml`：`models.default_chat_model` 与 `default_embedding_model` 指向 `ollama/qwen:7b` 与 `ollama/nomic-embed-text`，`api_base` 为 `http://localhost:11434`。
- 运行前需确保 Ollama 已下载两种模型：
  ```bash
  ollama list   # 期望包含 qwen:7b 与 nomic-embed-text
  ```

## 4. 构建索引
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate graphrag
set -a && source projects/paper_demo/.env && set +a
graphrag index --root projects/paper_demo --verbose
```
- 流程涵盖 `load_input_documents` → `extract_graph` → `generate_text_embeddings` 等 10 个 workflow。
- 终端将输出每个 workflow 的进度；完成后若看到 `Pipeline complete` 即表示成功。末尾的 `Unclosed client session` 警告来自 aiohttp，不影响结果。
- 产物目录：`projects/paper_demo/output/`
  - `entities.parquet` / `relationships.parquet`：知识图节点与边。
  - `text_units.parquet` / `documents.parquet`：原始分块与文档元数据。
  - `communities.parquet` / `community_reports.parquet`：聚类结果与摘要。
  - `lancedb/`：向量索引（供向量检索使用）。
  - `stats.json`：索引统计信息；`context.json` 为空属默认行为。
  - `logs/indexing-engine.log`：详细运行日志。

## 5. 示例查询（Global Search）
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate graphrag
set -a && source projects/paper_demo/.env && set +a
graphrag query \
  --root projects/paper_demo \
  --method global \
  --query "请总结这些论文如何利用金刚石色心实现量子网络"
```
- 输出示例：
  ```
  这些论文通过深入研究金刚石色心（diamond color centers）的特性...
  ```
- 若要改用 Local Search，只需把 `--method global` 换成 `--method local`。

## 6. 快速验证清单
- [x] `conda env list` 中含 `graphrag` 且当前已激活。
- [x] `projects/paper_demo/input` 下存在 8 个 `.txt`。
- [x] `projects/paper_demo/output` 下存在实体、关系、向量等 parquet/目录。
- [x] `graphrag query` 能返回含中文总结的答案。

## 7. 常见问题
1. **Ollama 404**：确认 `api_base` 配置为 `http://localhost:11434`（不要加 `/v1`），并确保 `ollama serve` 正常运行。
2. **实体聚合 KeyError: 'title'**：通常由 LLM 输出格式不符导致，可使用已覆盖 delimiter 的 `projects/paper_demo/prompts/extract_graph.txt`（当前版本已修复）。
3. **显存占用过高**：在 `settings.yaml` 中调低 `models.default_chat_model.concurrent_requests`（已设为 2），必要时减少 `extract_graph` 的 `num_threads`。

按照以上步骤即可在 conda `graphrag` 环境中复现索引与查询。EOF
