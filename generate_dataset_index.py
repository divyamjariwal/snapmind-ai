import json
import csv
from pathlib import Path

metadata_dir = Path("data/metadata")

rows = []

for file in metadata_dir.glob("*.json"):

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows.append({
        "id": file.stem,
        "category": data["category"],
        "topic": data["topic"],
        "document_type": data["document_type"],
        "summary": data["summary"],
    })

rows.sort(
    key=lambda x: (
        x["category"],
        x["topic"]
    )
)

with open(
    "dataset_index.csv",
    "w",
    newline="",
    encoding="utf-8"
) as csvfile:

    writer = csv.DictWriter(
        csvfile,
        fieldnames=[
            "id",
            "category",
            "topic",
            "document_type",
            "summary",
        ]
    )

    writer.writeheader()
    writer.writerows(rows)

print(f"Indexed {len(rows)} screenshots.")