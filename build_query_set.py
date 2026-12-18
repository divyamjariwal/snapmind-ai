"""
Merge annotations/queries_*.json into the evaluation query set.

    python build_query_set.py                      # -> eval_queries_snapmind.json

* One query per (screenshot, query type, annotator); skipped screenshots are dropped.
* The screenshot the query was written for is relevant with grade 2. Other
  relevant screenshots are added on Day 3 from pooled relevance judgments.
* dev/test split is assigned per *screenshot* (about 20% dev), so both
  queries for one screenshot always land in the same split.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


DEV_FRACTION = 0.2


def split_for(doc_id):
    bucket = int(hashlib.md5(doc_id.encode("utf-8")).hexdigest(), 16) % 100
    return "dev" if bucket < DEV_FRACTION * 100 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="annotations")
    ap.add_argument("--out", default="eval_queries_snapmind.json")
    args = ap.parse_args()

    files = sorted(Path(args.annotations).glob("queries_*.json"))
    if not files:
        raise SystemExit(f"No annotation files in {args.annotations}/ (run annotate_queries.py first)")

    queries, skipped, per_annotator = [], 0, Counter()
    for f in files:
        answers = json.loads(f.read_text(encoding="utf-8"))
        for doc_id, a in sorted(answers.items()):
            if a.get("skipped"):
                skipped += 1
                continue
            for qtype in ("keyword", "descriptive"):
                text = (a.get(qtype) or "").strip()
                if not text:
                    continue
                queries.append({
                    "qid": f"{doc_id[:8]}_{qtype[:4]}_{a['annotator']}",
                    "query": text,
                    "query_type": qtype,
                    "relevant": {doc_id: 2},
                    "split": split_for(doc_id),
                    "annotator": a["annotator"],
                })
                per_annotator[a["annotator"]] += 1

    Path(args.out).write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")

    splits = Counter(q["split"] for q in queries)
    types = Counter(q["query_type"] for q in queries)
    print(f"Wrote {len(queries)} queries to {args.out}")
    print(f"  screenshots: {len({next(iter(q['relevant'])) for q in queries})}  (skipped: {skipped})")
    print(f"  types: {dict(types)}   splits: {dict(splits)}")
    print(f"  per annotator: {dict(per_annotator)}")
    print(f"Check leakage:  python evaluate.py --dataset {args.out} --split all --audit-leakage")


if __name__ == "__main__":
    main()
