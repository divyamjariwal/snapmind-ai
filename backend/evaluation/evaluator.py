"""
Runs an experiment suite and writes everything the paper needs.

Output folder (results/<name>/):
    report.md        tables: metrics, significance, per query type, latency, indexing
    metrics.csv      system, metric, mean, 95% CI
    per_query.csv    per-query scores (+ QA-RRF alpha) for every system and metric
    significance.csv paired tests vs the reference system (raw and Holm-corrected p)
    latency.csv      per-query, per-stage latency
    runs/*.trec      TREC-format run files (re-usable with any IR toolkit)
    config.json      every pipeline config + environment / hardware
"""

import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from backend.evaluation import metrics as M
from backend.evaluation.corpus import load_corpus
from backend.evaluation.experiments import REFERENCE
from backend.evaluation.leakage import audit, format_audit
from backend.evaluation.pipeline import EvalPipelineFactory
from backend.evaluation.queries import load_queries


TABLE_METRICS = [
    "precision@5", "recall@5", "ndcg@5", "ndcg@10", "hit_rate@1",
    "map@100", "mrr@100", "r-precision",
]
SIGNIFICANCE_METRICS = ["ndcg@10", "mrr@100", "r-precision", "recall@5"]
ALPHA = 0.05


def _environment():
    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import psutil
        env["cpu_cores_logical"] = psutil.cpu_count()
        env["ram_total_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    except ImportError:
        pass
    return env


def _memory_mb():
    try:
        import psutil
        info = psutil.Process().memory_info()
        out = {"rss_mb": info.rss / 1e6}
        if hasattr(info, "peak_wset"):  # Windows
            out["peak_mb"] = info.peak_wset / 1e6
        return out
    except ImportError:
        return {}


class Evaluator:

    def __init__(
        self,
        dataset_path="eval_queries_snapmind.json",
        metadata_dir="data/metadata",
        split="test",
        ks=(1, 3, 5, 10),
        depth=100,
        out_dir="results",
        name=None,
    ):
        self.records = load_corpus(metadata_dir)
        self.queries = load_queries(dataset_path, split=split)
        self.dataset_path = dataset_path
        self.split = split
        self.depth = depth
        self.metrics = M.metric_names(ks)
        self.table_metrics = [m for m in TABLE_METRICS if m in self.metrics]
        self.sig_metrics = [m for m in SIGNIFICANCE_METRICS if m in self.metrics]
        self.qrels = M.build_qrels(self.queries)
        self.factory = EvalPipelineFactory(self.records)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.out = Path(out_dir) / (name or stamp)

    # ------------------------------------------------------------------
    def run(self, configs, reference=REFERENCE):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "runs").mkdir(exist_ok=True)

        print(f"Corpus: {len(self.records)} screenshots | "
              f"Queries ({self.split}): {len(self.queries)}")

        results = {}
        for config in configs:
            print(f"\n▶ {config.name}")
            t0 = time.perf_counter()
            pipeline = self.factory.build(config)
            rankings, timings, alphas = {}, [], []
            for i, q in enumerate(self.queries, 1):
                out = pipeline.search(q.text, depth=self.depth)
                rankings[q.qid] = out.ranking
                timings.append(out.timings)
                if out.alpha is not None:
                    alphas.append(out.alpha)
                if i % 50 == 0:
                    print(f"   {i}/{len(self.queries)} queries")

            run = M.build_run(rankings, config.name)
            run.save(str(self.out / "runs" / f"{_slug(config.name)}.trec"), kind="trec")
            scores = M.per_query_scores(self.qrels, run, self.metrics)
            results[config.name] = {
                "config": config,
                "scores": scores,
                "timings": timings,
                "alphas": alphas,
            }
            mean = {m: np.mean(list(v.values())) for m, v in scores.items()}
            print(f"   nDCG@10={mean.get('ndcg@10', float('nan')):.3f}  "
                  f"MRR={mean['mrr@100']:.3f}  R-Prec={mean['r-precision']:.3f}  "
                  f"({time.perf_counter() - t0:.1f}s)")

        self._write(results, reference)
        print(f"\nReport written to {self.out / 'report.md'}")
        return results

    # ------------------------------------------------------------------
    def _write(self, results, reference):
        qids = [q.qid for q in self.queries]
        systems = list(results)
        ref = reference if reference in results else None

        # ---- means + CIs ------------------------------------------------
        summary = {}
        for s in systems:
            summary[s] = {}
            for m in self.metrics:
                vals = [results[s]["scores"][m][q] for q in qids]
                lo, hi = M.bootstrap_ci(vals)
                summary[s][m] = (float(np.mean(vals)), lo, hi)

        with open(self.out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["system", "metric", "mean", "ci95_low", "ci95_high"])
            for s in systems:
                for m in self.metrics:
                    w.writerow([s, m, *(f"{v:.4f}" for v in summary[s][m])])

        # ---- significance vs reference -----------------------------------
        sig = {}
        if ref:
            for m in self.sig_metrics:
                ref_vals = [results[ref]["scores"][m][q] for q in qids]
                raw = {
                    s: M.paired_randomization_test(
                        ref_vals, [results[s]["scores"][m][q] for q in qids]
                    )
                    for s in systems if s != ref
                }
                adj = M.holm_correction(raw) if raw else {}
                for s in raw:
                    sig[(s, m)] = (raw[s], adj[s])

        with open(self.out / "significance.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["reference", "system", "metric", "delta", "p_raw", "p_holm"])
            for (s, m), (p_raw, p_holm) in sig.items():
                delta = summary[ref][m][0] - summary[s][m][0]
                w.writerow([ref, s, m, f"{delta:.4f}", f"{p_raw:.5f}", f"{p_holm:.5f}"])

        # ---- per-query export ----------------------------------------------
        alpha = {s: dict(zip(qids, results[s]["alphas"]))
                 for s in systems if len(results[s]["alphas"]) == len(qids)}
        with open(self.out / "per_query.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["qid", "query", "query_type", "n_relevant", "system", "qa_alpha", *self.metrics])
            for q in self.queries:
                for s in systems:
                    a = alpha.get(s, {}).get(q.qid)
                    w.writerow([q.qid, q.text, q.query_type, len(q.relevant), s,
                                "" if a is None else f"{a:.3f}",
                                *(f"{results[s]['scores'][m][q.qid]:.4f}" for m in self.metrics)])

        # ---- latency ------------------------------------------------------------
        stages = ["bm25", "dense", "clip", "fusion", "rerank", "total"]
        with open(self.out / "latency.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["system", "qid", *[f"{st}_ms" for st in stages]])
            for s in systems:
                for q, t in zip(qids, results[s]["timings"]):
                    w.writerow([s, q, *(f"{t[st] * 1000:.2f}" if st in t else "" for st in stages)])

        # ---- config + environment -----------------------------------------------
        env = _environment()
        env.update(_memory_mb())
        with open(self.out / "config.json", "w", encoding="utf-8") as f:
            json.dump({
                "dataset": str(self.dataset_path),
                "split": self.split,
                "n_docs": len(self.records),
                "n_queries": len(self.queries),
                "depth": self.depth,
                "reference": ref,
                "systems": [results[s]["config"].to_dict() for s in systems],
                "index_build_seconds": self.factory.index_stats,
                "environment": env,
            }, f, indent=2, ensure_ascii=False)

        # ---- markdown report ------------------------------------------------------
        md = [f"# Evaluation report: {self.out.name}", ""]
        md += self._dataset_section()
        md += self._main_table(systems, summary, sig, ref)
        md += self._significance_table(systems, summary, sig, ref)
        md += self._query_type_table(systems, results, qids)
        md += self._latency_table(systems, results)
        md += self._qa_rrf_section(systems, results)
        md += self._indexing_section(env)
        md += ["", format_audit(audit(self.queries, self.records)), ""]
        (self.out / "report.md").write_text("\n".join(md), encoding="utf-8")

    # ---- report sections --------------------------------------------------------
    def _dataset_section(self):
        n_rel = [len(q.relevant) for q in self.queries]
        types = {}
        for q in self.queries:
            types[q.query_type] = types.get(q.query_type, 0) + 1
        return [
            "## Dataset",
            "",
            f"- Screenshots indexed: **{len(self.records)}**",
            f"- Queries ({self.split} split): **{len(self.queries)}** "
            f"({', '.join(f'{k}: {v}' for k, v in sorted(types.items()))})",
            f"- Relevant screenshots per query: mean {np.mean(n_rel):.2f}, "
            f"min {min(n_rel)}, max {max(n_rel)}",
            f"- Highest possible mean P@5 on this query set: **{M.p_at_k_ceiling(self.queries, 5):.3f}** "
            "(P@5 cannot exceed this, which is why R-Precision and nDCG are the headline metrics)",
            "",
        ]

    def _main_table(self, systems, summary, sig, ref):
        best = {m: max(summary[s][m][0] for s in systems) for m in self.table_metrics}
        head = "| System | " + " | ".join(M.label(m) for m in self.table_metrics) + " |"
        rows = ["## Retrieval effectiveness", "", head,
                "|---|" + "---:|" * len(self.table_metrics)]
        for s in systems:
            cells = []
            for m in self.table_metrics:
                v = summary[s][m][0]
                cell = f"{v:.3f}"
                if np.isclose(v, best[m]):
                    cell = f"**{cell}**"
                if (s, m) in sig and sig[(s, m)][1] < ALPHA:
                    cell += "†"
                cells.append(cell)
            name = f"**{s}**" if s == ref else s
            rows.append(f"| {name} | " + " | ".join(cells) + " |")
        note = "Bold = best in column."
        if ref:
            note += (f" † = significantly different from **{ref}** "
                     f"(paired randomization test, Holm-corrected p < {ALPHA}); tested on "
                     f"{', '.join(M.label(m) for m in self.sig_metrics)}.")
        return rows + ["", note, ""]

    def _significance_table(self, systems, summary, sig, ref):
        if not ref or not sig:
            return []
        rows = [f"## Significance vs {ref}", "",
                "| System | " + " | ".join(
                    f"Δ{M.label(m)} (p_holm)" for m in self.sig_metrics) + " |",
                "|---|" + "---:|" * len(self.sig_metrics)]
        for s in systems:
            if s == ref:
                continue
            cells = []
            for m in self.sig_metrics:
                delta = summary[ref][m][0] - summary[s][m][0]
                p = sig[(s, m)][1]
                cells.append(f"{delta:+.3f} ({p:.3g})")
            rows.append(f"| {s} | " + " | ".join(cells) + " |")
        rows += ["", f"Δ = {ref} minus system (positive = {ref} is better). "
                 "95% bootstrap confidence intervals for every mean are in metrics.csv.", ""]
        return rows

    def _query_type_table(self, systems, results, qids):
        types = sorted({q.query_type for q in self.queries})
        if len(types) < 2:
            return []
        metric = "ndcg@10" if "ndcg@10" in self.metrics else self.metrics[0]
        by_type = {t: [q.qid for q in self.queries if q.query_type == t] for t in types}
        rows = [f"## {M.label(metric)} by query type", "",
                "| System | " + " | ".join(f"{t} (n={len(by_type[t])})" for t in types) + " |",
                "|---|" + "---:|" * len(types)]
        for s in systems:
            cells = [f"{np.mean([results[s]['scores'][metric][q] for q in by_type[t]]):.3f}"
                     for t in types]
            rows.append(f"| {s} | " + " | ".join(cells) + " |")
        return rows + [""]

    def _latency_table(self, systems, results):
        rows = ["## Query latency (ms, CPU)", "",
                "| System | mean | p50 | p95 | BM25 | Dense | CLIP | Fusion | Rerank |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for s in systems:
            t = results[s]["timings"]
            total = np.array([x["total"] for x in t]) * 1000

            def stage(name):
                vals = [x[name] for x in t if name in x]
                return f"{np.mean(vals) * 1000:.1f}" if vals else "–"

            rows.append(
                f"| {s} | {total.mean():.1f} | {np.percentile(total, 50):.1f} | "
                f"{np.percentile(total, 95):.1f} | {stage('bm25')} | {stage('dense')} | {stage('clip')} | "
                f"{stage('fusion')} | {stage('rerank')} |"
            )
        return rows + ["", "Dense = query encoding + similarity search. "
                       "Rerank = one batched cross-encoder pass over the top candidates.", ""]

    def _qa_rrf_section(self, systems, results):
        # QA-RRF yields one alpha per query, in query order.
        types = sorted({q.query_type for q in self.queries})
        qtypes = [q.query_type for q in self.queries]
        rows = []
        for s in systems:
            a = results[s]["alphas"]
            if not a or len(a) != len(qtypes):
                continue
            if not rows:
                rows = ["## QA-RRF lexical weight α per query", "",
                        "α = BM25 weight (0.5 = standard RRF). Higher α for keyword-style "
                        "queries than for descriptive ones shows QA-RRF adapting as intended.", "",
                        "| System | mean α | min | max | α > 0.5 | "
                        + " | ".join(f"mean α: {t}" for t in types) + " |",
                        "|---|---:|---:|---:|---:|" + "---:|" * len(types)]
            a = np.array(a)
            per_type = [f"{a[[i for i, t in enumerate(qtypes) if t == ty]].mean():.3f}" for ty in types]
            rows.append(f"| {s} | {a.mean():.3f} | {a.min():.2f} | {a.max():.2f} | "
                        f"{(a > 0.5).mean():.1%} | " + " | ".join(per_type) + " |")
        return rows + [""] if rows else []

    def _indexing_section(self, env):
        rows = ["## Index build and model load (seconds)", "",
                "| Component | Seconds |", "|---|---:|"]
        for k, v in self.factory.index_stats.items():
            rows.append(f"| {k} | {v:.2f} |")
        rows += ["", "Embedding times may come from data/eval_cache (cached on the first run).",
                 "", "## Environment", ""]
        rows += [f"- {k}: {v:.0f}" if isinstance(v, float) else f"- {k}: {v}"
                 for k, v in env.items()]
        return rows


def _slug(name):
    keep = "".join(c if c.isalnum() else "_" for c in name)
    return "_".join(p for p in keep.split("_") if p).lower()
