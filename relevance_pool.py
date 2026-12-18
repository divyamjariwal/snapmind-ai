"""
Pooled relevance judgments (TREC-style) for the human-written query set.

Each query was written for one screenshot (grade 2), but other screenshots
can also satisfy it ("python error" matches several tracebacks). Pooling finds
them: take the top-N results of EVERY system, have a person grade the new
candidates, and merge the grades into the query set.

Steps
-----
1. Run the baseline systems (lexical, dense, CLIP, hybrid, reranked) on all
   queries (dev + test), keeping the run files:
       python evaluate.py --dataset eval_queries_snapmind.json --suite baselines --split all --name pool_runs

2. Build the pool (top 5 per system per query):
       python relevance_pool.py pool --runs results/pool_runs/runs

3. Grade it (Streamlit). A second person grades the agreement subset:
       streamlit run judge_pool.py

4. Merge grades into the query set and compute inter-annotator agreement:
       python relevance_pool.py merge --primary annotations/judgments_snapmind_<you>.json \
                                      --second  annotations/judgments_snapmind_<friend>.json
   -> eval_queries_snapmind_judged.json   (use this for every reported result)
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from backend.evaluation.corpus import load_corpus


AGREEMENT_FRACTION = 0.2


def read_trec(path):
    """TREC run -> {qid: [doc_id, ...]} in rank order."""
    runs = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc, rank = parts[0], parts[1], parts[2], int(parts[3])
            runs.setdefault(qid, []).append((rank, doc))
    return {q: [d for _, d in sorted(v)] for q, v in runs.items()}


def in_agreement_subset(qid):
    bucket = int(hashlib.md5(("agree|" + qid).encode("utf-8")).hexdigest(), 16) % 100
    return bucket < AGREEMENT_FRACTION * 100


# ---------------------------------------------------------------------------
def cmd_pool(args):
    queries = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    images = {r.doc_id: r.image_path for r in load_corpus(args.metadata_dir)}
    run_files = sorted(Path(args.runs).glob("*.trec"))
    if not run_files:
        raise SystemExit(f"No .trec files in {args.runs}")
    runs = [read_trec(f) for f in run_files]

    pool, sizes = [], []
    for q in queries:
        qid = q["qid"]
        known = set(q["relevant"])
        candidates = []
        for run in runs:
            for doc in run.get(qid, [])[: args.depth]:
                if doc not in known and doc not in candidates and doc != "__none__":
                    candidates.append(doc)
        # Hide which system / rank a candidate came from.
        random.Random(qid).shuffle(candidates)
        sizes.append(len(candidates))
        pool.append({
            "qid": qid,
            "query": q["query"],
            "query_type": q.get("query_type", ""),
            "agreement_subset": in_agreement_subset(qid),
            "candidates": [{"doc_id": d, "image": images.get(d, "")} for d in candidates],
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(pool, indent=2, ensure_ascii=False), encoding="utf-8")
    n_agree = sum(p["agreement_subset"] for p in pool)
    print(f"Pooled {len(run_files)} runs at depth {args.depth}: {len(pool)} queries, "
          f"{sum(sizes)} candidates to grade (mean {sum(sizes) / len(pool):.1f}/query)")
    print(f"Agreement subset for the second annotator: {n_agree} queries")
    print(f"Wrote {args.out}. Next: streamlit run judge_pool.py")


# ---------------------------------------------------------------------------
def cohens_kappa(a, b, labels):
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def cmd_merge(args):
    queries = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    primary = json.loads(Path(args.primary).read_text(encoding="utf-8"))

    added, judged = Counter(), 0
    for q in queries:
        j = primary.get(q["qid"])
        if not j:
            continue
        judged += 1
        for doc, grade in j["grades"].items():
            if grade >= 1 and doc not in q["relevant"]:
                q["relevant"][doc] = grade
                added[grade] += 1
        q["judged_by"] = j.get("annotator", "")

    Path(args.out).write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")
    n_rel = [len(q["relevant"]) for q in queries]
    print(f"Judged queries: {judged}/{len(queries)}"
          + ("  <- some queries are not judged yet" if judged < len(queries) else ""))
    print(f"Extra relevant screenshots found by pooling: grade 2: {added[2]}, grade 1: {added[1]}")
    print(f"Relevant per query now: mean {sum(n_rel) / len(n_rel):.2f}, max {max(n_rel)}")
    print(f"Wrote {args.out}")

    if args.second:
        second = json.loads(Path(args.second).read_text(encoding="utf-8"))
        a, b = [], []
        for qid, j2 in second.items():
            j1 = primary.get(qid)
            if not j1:
                continue
            for doc, g2 in j2["grades"].items():
                if doc in j1["grades"]:
                    a.append(j1["grades"][doc])
                    b.append(g2)
        k3 = cohens_kappa(a, b, labels=(0, 1, 2))
        k2 = cohens_kappa([int(x > 0) for x in a], [int(x > 0) for x in b], labels=(0, 1))
        agree = sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan")
        print("\nInter-annotator agreement "
              f"({len(a)} doubly-graded pairs over {len(set(second) & set(primary))} queries):")
        print(f"  raw agreement            {agree:.3f}")
        print(f"  Cohen's kappa (0/1/2)    {k3:.3f}")
        print(f"  Cohen's kappa (binary)   {k2:.3f}")
        print("  (kappa > 0.6 is usually reported as substantial agreement)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pool", help="build the judging pool from run files")
    p.add_argument("--runs", required=True, help="folder of .trec run files")
    p.add_argument("--dataset", default="eval_queries_snapmind.json")
    p.add_argument("--metadata-dir", default="data/metadata")
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--out", default="annotations/pool_snapmind.json")
    p.set_defaults(func=cmd_pool)

    m = sub.add_parser("merge", help="merge grades into the query set + kappa")
    m.add_argument("--primary", required=True, help="annotations/judgments_snapmind_<name>.json")
    m.add_argument("--second", default=None, help="second annotator's file (agreement subset)")
    m.add_argument("--dataset", default="eval_queries_snapmind.json")
    m.add_argument("--out", default="eval_queries_snapmind_judged.json")
    m.set_defaults(func=cmd_merge)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
