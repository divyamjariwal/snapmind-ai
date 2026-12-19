"""
Tune QA-RRF on the DEV split, never on test.

Grid-searches the two QA-RRF hyper-parameters on the fused ranking without
the reranker (fast, and it isolates the fusion step):

    tau          a query term counts as "specific" if it occurs in at most
                 tau * N documents
    alpha range  [alpha_min, alpha_max], the BM25 weight for fully vague and
                 fully specific queries

The best setting is written to config/tuned_params.json, which
backend/evaluation/experiments.py applies to every QA-RRF system. Standard RRF
(alpha = 0.5 for every query) is scored on the same dev queries for reference.

    python scripts/tune.py --dataset eval_queries_snapmind.json
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for `backend`

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.evaluation import metrics as M
from backend.evaluation.corpus import load_corpus
from backend.evaluation.experiments import TUNED_PATH
from backend.evaluation.pipeline import EvalPipelineFactory, PipelineConfig
from backend.evaluation.queries import load_queries


TAUS = [0.05, 0.01, 0.02, 0.1, 0.2, 0.3]                 # default first: wins ties
ALPHA_RANGES = [(0.2, 0.8), (0.3, 0.7), (0.1, 0.9), (0.0, 1.0)]


def score(factory, config, queries, qrels, metric):
    pipeline = factory.build(config)
    rankings, alphas = {}, []
    for q in queries:
        out = pipeline.search(q.text, depth=100)
        rankings[q.qid] = out.ranking
        if out.alpha is not None:
            alphas.append(out.alpha)
    run = M.build_run(rankings, config.name)
    per_query = M.per_query_scores(qrels, run, [metric])[metric]
    return float(np.mean(list(per_query.values()))), per_query, alphas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="eval_queries_snapmind.json")
    ap.add_argument("--metadata-dir", default="data/metadata")
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--out", default="results/tuning")
    ap.add_argument("--dry-run", action="store_true", help="don't write config/tuned_params.json")
    args = ap.parse_args()

    queries = load_queries(args.dataset, split="dev")
    qrels = M.build_qrels(queries)
    factory = EvalPipelineFactory(load_corpus(args.metadata_dir))
    print(f"Tuning on {len(queries)} DEV queries, objective {args.metric}")
    if len(queries) < 30:
        print("  warning: fewer than 30 dev queries, so the chosen setting may be noisy")

    base, base_pq, _ = score(factory, PipelineConfig(name="RRF", fusion="rrf"), queries, qrels, args.metric)
    print(f"  standard RRF: {base:.4f}")

    rows, best = [], None
    for lo, hi in ALPHA_RANGES:
        for tau in TAUS:
            cfg = PipelineConfig(name="QA-RRF", fusion="qa-rrf", qa_tau=tau,
                                 qa_alpha_min=lo, qa_alpha_max=hi)
            value, pq, alphas = score(factory, cfg, queries, qrels, args.metric)
            rows.append({"qa_tau": tau, "qa_alpha_min": lo, "qa_alpha_max": hi,
                         args.metric: round(value, 4), "delta_vs_rrf": round(value - base, 4),
                         "mean_alpha": round(float(np.mean(alphas)), 3)})
            print(f"  tau={tau:<5} alpha=[{lo:.1f},{hi:.1f}]  {value:.4f}  ({value - base:+.4f})")
            if best is None or value > best[0] + 1e-9:
                best = (value, cfg, pq)

    value, cfg, pq = best
    qids = list(pq)
    p = M.paired_randomization_test([pq[q] for q in qids], [base_pq[q] for q in qids])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "qa_rrf_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    result = {
        "qa_tau": cfg.qa_tau,
        "qa_alpha_min": cfg.qa_alpha_min,
        "qa_alpha_max": cfg.qa_alpha_max,
        "objective": args.metric,
        "dev_score": round(value, 4),
        "dev_score_standard_rrf": round(base, 4),
        "dev_p_value_vs_rrf": round(p, 4),
        "n_dev_queries": len(queries),
        "dataset": args.dataset,
        "tuned_at": datetime.now().isoformat(timespec="seconds"),
    }
    print(f"\nBest: tau={cfg.qa_tau}, alpha=[{cfg.qa_alpha_min}, {cfg.qa_alpha_max}]  "
          f"{args.metric}={value:.4f} vs RRF {base:.4f} (dev p={p:.3g})")
    print(f"Grid written to {out / 'qa_rrf_grid.csv'}")
    if args.dry_run:
        print("Dry run: config/tuned_params.json not written.")
    else:
        TUNED_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Saved {TUNED_PATH}; every QA-RRF system now uses these values.")


if __name__ == "__main__":
    main()
