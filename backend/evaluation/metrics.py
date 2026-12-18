"""
IR metrics (via ranx) and significance testing.

Metrics reported at each cutoff K: Precision@K, Recall@K, nDCG@K, Hit@K,
plus MAP, MRR and R-Precision.

Why R-Precision and nDCG are the headline numbers: when a query has only
one relevant screenshot, Precision@5 can never go above 0.2, so P@5 mostly
measures how many relevant items each query has, not how good the system is.
R-Precision (precision at R = number of relevant items) and nDCG (graded,
normalised by the ideal ranking) do not have that ceiling.

Significance: two-sided paired randomization (sign-flip) test on per-query
scores, Holm-Bonferroni correction across the comparisons in a table, and
95% percentile-bootstrap confidence intervals on each mean.
"""

import numpy as np
from ranx import Qrels, Run, evaluate


SUMMARY_METRICS = ["map@100", "mrr@100", "r-precision"]
METRIC_LABELS = {
    "precision": "P", "recall": "R", "ndcg": "nDCG", "hit_rate": "Hit",
    "map@100": "MAP", "mrr@100": "MRR", "r-precision": "R-Prec",
}


def metric_names(ks=(1, 3, 5, 10)):
    names = []
    for base in ("precision", "recall", "ndcg", "hit_rate"):
        names += [f"{base}@{k}" for k in ks]
    return names + SUMMARY_METRICS


def label(metric):
    if metric in METRIC_LABELS:
        return METRIC_LABELS[metric]
    base, k = metric.split("@")
    return f"{METRIC_LABELS.get(base, base)}@{k}"


def build_qrels(queries):
    return Qrels({q.qid: dict(q.relevant) for q in queries})


def build_run(rankings, name):
    """rankings: qid -> [(doc_id, score)] best first. Scores are replaced by
    rank-based scores so ties can never reorder documents inside ranx."""
    run = {}
    for qid, ranking in rankings.items():
        n = len(ranking)
        run[qid] = {d: float(n - i) for i, (d, _) in enumerate(ranking)} or {"__none__": 0.0}
    return Run(run, name=name)


def per_query_scores(qrels, run, metrics):
    """Returns metric -> {qid: score}."""
    evaluate(qrels, run, metrics, make_comparable=True, save_results_in_run=True)
    return {m: dict(run.scores[m]) for m in metrics}


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def paired_randomization_test(a, b, n_permutations=10000, seed=42):
    """Two-sided paired randomization test on the mean difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    observed = abs(diff.mean())
    if np.allclose(diff, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_permutations, diff.size))
    permuted = np.abs((signs * diff).mean(axis=1))
    return float((np.sum(permuted >= observed - 1e-12) + 1) / (n_permutations + 1))


def holm_correction(pvalues):
    """pvalues: dict name -> p. Returns dict name -> Holm-adjusted p."""
    items = sorted(pvalues.items(), key=lambda x: x[1])
    m = len(items)
    adjusted, running_max = {}, 0.0
    for i, (name, p) in enumerate(items):
        running_max = max(running_max, min(1.0, (m - i) * p))
        adjusted[name] = running_max
    return adjusted


def bootstrap_ci(values, n_resamples=2000, alpha=0.05, seed=42):
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_resamples, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def p_at_k_ceiling(queries, k):
    """Best possible mean Precision@k given how many items are relevant per query."""
    return float(np.mean([min(len(q.relevant), k) / k for q in queries]))
