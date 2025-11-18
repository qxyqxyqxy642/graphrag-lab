import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1] / "projects/paper_demo/output"
OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data/train_from_graph.jsonl"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    entities = pd.read_parquet(ROOT / "entities.parquet")
    relationships = pd.read_parquet(ROOT / "relationships.parquet")
    text_units = pd.read_parquet(ROOT / "text_units.parquet").set_index("id")
    documents = pd.read_parquet(ROOT / "documents.parquet").set_index("id")

    entity_type_map = entities.set_index("title")["type"].to_dict()

    samples: list[dict] = []
    for _, row in relationships.iterrows():
        tu_ids = row["text_unit_ids"]
        if isinstance(tu_ids, np.ndarray):
            tu_ids = tu_ids.tolist()
        if not tu_ids:
            continue
        tu_id = tu_ids[0]
        if tu_id not in text_units.index:
            continue

        tu = text_units.loc[tu_id]
        doc_ids = tu["document_ids"]
        if isinstance(doc_ids, np.ndarray):
            doc_ids = doc_ids.tolist()
        doc_title = "Unknown"
        if doc_ids:
            doc_id = doc_ids[0]
            if doc_id in documents.index:
                doc_title = documents.loc[doc_id]["title"]

        snippet = tu["text"].replace("\n", " ").strip()
        if not snippet:
            continue

        descriptions = row["description"]
        if isinstance(descriptions, list) and descriptions:
            rel_desc = descriptions[0]
        else:
            rel_desc = ""

        source = row["source"]
        target = row["target"]

        output_obj = {
            "entities": [
                {"name": source, "type": entity_type_map.get(source)},
                {"name": target, "type": entity_type_map.get(target)},
            ],
            "relationships": [
                {
                    "source": source,
                    "target": target,
                    "description": rel_desc,
                }
            ],
        }

        samples.append(
            {
                "instruction": (
                    "请从下面的文献段落中抽取所有重要实体，并列出它们之间的关系。"
                    "输出 JSON，包含 entities 和 relationships 两个字段。"
                    "entities: [{\"name\":实体名, \"type\":实体类型或null}]；"
                    "relationships: [{\"source\":源实体, \"target\":目标实体, \"description\":关系说明}]。"
                    "只返回 JSON。"
                ),
                "input": f"文档: {doc_title}\n段落: {snippet}",
                "output": json.dumps(output_obj, ensure_ascii=False),
            }
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for item in samples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"构造训练样本 {len(samples)} 条，已写入 {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

