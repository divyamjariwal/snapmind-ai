"""
Evaluation query set loading.

Two JSON formats are accepted.

1. New format (use this for the human-written queries):

    [
      {
        "qid": "q001",
        "query": "the page showing my gate marks",
        "query_type": "descriptive",        # keyword | descriptive | conceptual
        "relevant": {"<doc_id>": 2, "<doc_id>": 1},   # graded 0/1/2 (or a list = all grade 1)
        "split": "test"                      # optional: dev | test
      }
    ]

2. Legacy format (legacy/generate_evaluation_dataset.py, superseded):

    [{"query": "...", "category": "...", "relevant": ["<doc_id>", ...]}]

If a query has no ``split`` it is assigned deterministically: about 20% go to
``dev`` (for tuning thresholds such as the QA-RRF document-frequency cut-off)
and the rest to ``test`` (the only numbers reported in the paper).
"""

import hashlib
import json
from dataclasses import dataclass


DEV_FRACTION = 0.2


@dataclass
class EvalQuery:
    qid: str
    text: str
    relevant: dict  # doc_id -> grade (int >= 1)
    query_type: str = "unknown"
    split: str = "test"


def _assign_split(key: str) -> str:
    bucket = int(hashlib.md5(key.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if bucket < DEV_FRACTION * 100 else "test"


def _normalise_relevant(relevant) -> dict:
    if isinstance(relevant, dict):
        return {str(d): int(g) for d, g in relevant.items() if int(g) > 0}
    return {str(d): 1 for d in relevant}


def load_queries(path, split="test") -> list[EvalQuery]:
    """Loads queries and keeps those in ``split`` (dev | test | all)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    queries = []
    for i, item in enumerate(raw):
        qid = str(item.get("qid") or f"q{i:04d}")
        relevant = _normalise_relevant(item.get("relevant", []))
        if not relevant:
            continue
        queries.append(
            EvalQuery(
                qid=qid,
                text=item["query"],
                relevant=relevant,
                query_type=item.get("query_type", "legacy" if "qid" not in item else "unknown"),
                split=item.get("split") or _assign_split(qid + "|" + item["query"]),
            )
        )

    if split != "all":
        queries = [q for q in queries if q.split == split]
    if not queries:
        raise ValueError(f"No queries with split='{split}' in {path}")
    return queries
