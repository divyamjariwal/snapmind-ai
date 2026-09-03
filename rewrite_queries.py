import json

with open("evaluation_dataset.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

replacements = {
    "gate result": "gate score",
    "artificial intelligence": "ai notes",
    "artificial intelligence and machine learning": "machine learning notes",
    "convolutional neural networks": "cnn notes",
    "deep learning": "deep learning notes",
    "linear regression": "linear regression notes",
    "random variables": "probability notes",
    "feature engineering": "feature engineering",
    "resume": "resume pdf",
    "invoice": "invoice document",
    "government certificate": "government certificate",
    "restaurant menu": "restaurant menu",
    "shopping": "shopping receipt",
    "medical report": "medical report",
}

for sample in dataset:

    q = sample["query"].lower().strip()

    for key, value in replacements.items():

        if key == q:

            sample["query"] = value

with open(
    "evaluation_dataset.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        dataset,
        f,
        indent=4,
        ensure_ascii=False,
    )

print("Queries updated.")