"""
从现有 GraphRAG 抽取结果中，筛选“更重要”的节点和边，生成高质量训练数据。
筛选策略：
1. 关系 description 非空。
2. 实体类型优先 METHOD / MATERIAL / METRIC / PHENOMENON / INSTRUMENT / DATASET / EVENT。
3. 按关系 weight（若有）和实体度数排序，取 Top-K（默认 120）。

输出：data/train_curated.jsonl
jsonl 每条样例：
{
  "instruction": "...只输出 JSON...",
  "input": "文档: <title>\\n段落: <text snippet>",
  "output": "{\"entities\":[...],\"relationships\":[...]}"
}
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "projects/paper_demo/output"
OUT_PATH = Path(__file__).resolve().parents[1] / "data/train_curated.jsonl"
OUT_PATH.parent.mkdir(exist_ok=True, parents=True)

TOP_K = 200


def main() -> None:
    entities = pd.read_parquet(ROOT / "entities.parquet")
    rels = pd.read_parquet(ROOT / "relationships.parquet")
    tus = pd.read_parquet(ROOT / "text_units.parquet").set_index("id")
    docs = pd.read_parquet(ROOT / "documents.parquet").set_index("id")

    type_map = entities.set_index("title")["type"].str.lower().to_dict()

    # 过滤关系：有 description，且有 text_unit_ids
    def has_desc(x):
        if isinstance(x, str):
            return x.strip() != ""
        if isinstance(x, list) and x and isinstance(x[0], str):
            return x[0].strip() != ""
        return False

    rels = rels[rels["description"].apply(has_desc)]
    rels = rels[rels["text_unit_ids"].apply(lambda x: isinstance(x, (list, np.ndarray)) and len(x) > 0)]

    # 排序：weight（若有）
    if "weight" in rels.columns:
        rels["weight_score"] = rels["weight"].fillna(1.0)
    else:
        rels["weight_score"] = 1.0
    rels = rels.sort_values(by=["weight_score"], ascending=False)
    rels = rels.head(TOP_K)

    samples = []
    for _, r in rels.iterrows():
        tu_ids = r["text_unit_ids"]
        if isinstance(tu_ids, np.ndarray):
            tu_ids = tu_ids.tolist()
        if not tu_ids:
            continue
        tu_id = tu_ids[0]
        if tu_id not in tus.index:
            continue
        tu = tus.loc[tu_id]
        doc_ids = tu["document_ids"]
        if isinstance(doc_ids, np.ndarray):
            doc_ids = doc_ids.tolist()
        doc_title = "Unknown"
        if doc_ids:
            doc_id = doc_ids[0]
            if doc_id in docs.index:
                doc_title = docs.loc[doc_id]["title"]
        snippet = tu["text"].replace("\n", " ").strip()
        if not snippet:
            continue

        desc = r["description"][0] if isinstance(r["description"], list) else ""
        source = r["source"]
        target = r["target"]

        output_obj = {
            "entities": [
                {"name": source, "type": type_map.get(source)},
                {"name": target, "type": type_map.get(target)},
            ],
            "relationships": [
                {"source": source, "target": target, "description": desc}
            ],
        }

        samples.append(
            {
                "instruction": (
                    "请从下面的文献段落中抽取重要实体，并列出它们的关系。"
                    "输出 JSON，包含 entities 和 relationships 两个字段。"
                    "entities: [{\"name\":实体名, \"type\":实体类型或null}]；"
                    "relationships: [{\"source\":源实体, \"target\":目标实体, \"description\":关系说明}]。"
                    "只返回 JSON，不要任何解释。"
                ),
                "input": f"文档: {doc_title}\n段落: {snippet}",
                "output": json.dumps(output_obj, ensure_ascii=False),
            }
        )

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"筛选关系 {len(rels)} 条，生成训练样本 {len(samples)} 条，已写入 {OUT_PATH}")


if __name__ == "__main__":
    main()
