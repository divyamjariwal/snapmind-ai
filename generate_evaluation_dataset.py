import json
from pathlib import Path

metadata_dir = Path("data/metadata")

query_map = {}

for file in metadata_dir.glob("*.json"):

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    keywords = data.get("keywords", [])

    if keywords:
        query = " ".join(keywords[:2]).lower().strip()
    else:
        query = data["topic"].lower().strip()

    if query not in query_map:

        query_map[query] = {
            "query": query,
            "category": data["category"],
            "relevant": []
        }

    query_map[query]["relevant"].append(file.stem)

evaluation_dataset = sorted(
    query_map.values(),
    key=lambda x: (
        x["category"],
        x["query"]
    )
)

with open(
    "evaluation_dataset.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        evaluation_dataset,
        f,
        indent=4,
        ensure_ascii=False
    )

print(f"Generated {len(evaluation_dataset)} unique evaluation queries.")