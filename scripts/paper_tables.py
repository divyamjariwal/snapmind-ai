"""
Build the paper's tables from the results folders: LaTeX + Markdown.

    python scripts/paper_tables.py            # -> paper/tables.tex, paper/tables.md

Reads the folders the Day 4/5 commands write (any that are missing are
skipped, with a note):

    results/final_baselines            Table 1 (SnapMind-Bench) + Table 5 (query types)
    results/final_infovqa              Table 1 (ViDoRe-InfoVQA)
    results/final_ablation_fields      Table 2
    results/final_ablation_pipeline    Table 3
    results/final_rerank_tradeoff      Table 4
    results/cost                       Tables 6-8
    config/tuned_params.json           tuned QA-RRF settings (caption of Table 3)

Marks: bold = best in column; † = significantly different from the reference
system (paired randomization test, Holm-corrected p < 0.05).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for `backend`

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = [("ndcg@10", "nDCG@10"), ("mrr@100", "MRR"), ("r-precision", "R-Prec"), ("recall@5", "R@5")]
ALPHA = 0.05


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_result(folder):
    folder = Path(folder)
    if not (folder / "metrics.csv").exists():
        return None
    means, systems = {}, []
    for r in read_csv(folder / "metrics.csv"):
        if r["system"] not in systems:
            systems.append(r["system"])
        means[(r["system"], r["metric"])] = float(r["mean"])
    sig = {}
    if (folder / "significance.csv").exists():
        for r in read_csv(folder / "significance.csv"):
            sig[(r["system"], r["metric"])] = float(r["p_holm"])
    latency = defaultdict(list)
    if (folder / "latency.csv").exists():
        for r in read_csv(folder / "latency.csv"):
            if r["total_ms"]:
                latency[r["system"]].append(float(r["total_ms"]))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8")) \
        if (folder / "config.json").exists() else {}
    per_query = read_csv(folder / "per_query.csv") if (folder / "per_query.csv").exists() else []
    return {"systems": systems, "means": means, "sig": sig, "latency": latency,
            "config": config, "per_query": per_query, "folder": folder}


# ---------------------------------------------------------------------------
# table model -> LaTeX / Markdown
# ---------------------------------------------------------------------------
class Table:
    def __init__(self, label, caption, header, align, group_header=None):
        self.label, self.caption = label, caption
        self.header, self.align = header, align
        self.group_header = group_header      # [(text, span)] for a two-level header
        self.rows = []                        # list of list of (text, bold, dagger)

    def add(self, cells):
        self.rows.append([c if isinstance(c, tuple) else (str(c), False, False) for c in cells])

    def latex(self):
        def cell(c):
            text, bold, dag = c
            text = text.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("−", "--")
            text = text.replace("@", "@").replace("†", r"$^\dagger$")
            if bold:
                text = rf"\textbf{{{text}}}"
            return text + (r"$^\dagger$" if dag else "")
        # wide tables span both columns of a two-column (IEEE) layout
        env = "table*" if len(self.header) > 5 else "table"
        lines = [rf"\begin{{{env}}}[t]", r"\centering", r"\small",
                 rf"\caption{{{self.caption}}}", rf"\label{{tab:{self.label}}}",
                 rf"\begin{{tabular}}{{{self.align}}}", r"\toprule"]
        if self.group_header:
            parts, col, rules = [], 1, []
            for text, span in self.group_header:
                if span == 1:
                    parts.append(text)
                else:
                    parts.append(rf"\multicolumn{{{span}}}{{c}}{{{text}}}")
                    rules.append(rf"\cmidrule(lr){{{col}-{col + span - 1}}}")
                col += span
            lines += [" & ".join(parts) + r" \\", " ".join(rules)]
        lines.append(" & ".join(self.header) + r" \\")
        lines.append(r"\midrule")
        for row in self.rows:
            lines.append(" & ".join(cell(c) for c in row) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""]
        return "\n".join(lines)

    def markdown(self):
        def cell(c):
            text, bold, dag = c
            return (f"**{text}**" if bold else text) + ("†" if dag else "")
        head = list(self.header)
        if self.group_header:
            expanded, i = [], 0
            for text, span in self.group_header:
                for _ in range(span):
                    expanded.append(text if text else "")
                i += span
            head = [f"{g} {h}".strip() if g else h for g, h in zip(expanded, head)]
        align = ["---" if a == "l" else "---:" for a in self.align.replace("|", "")]
        lines = [f"**Table ({self.label}).** {self.caption}", "",
                 "| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"]
        lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in self.rows]
        return "\n".join(lines) + "\n"


def metric_cells(res, system, metrics, ref):
    cells = []
    for m, _ in metrics:
        v = res["means"].get((system, m))
        if v is None:
            cells.append(("–", False, False))
            continue
        best = max(res["means"].get((s, m), -1) for s in res["systems"])
        dag = system != ref and res["sig"].get((system, m), 1.0) < ALPHA
        cells.append((f"{v:.3f}", np.isclose(v, best), dag))
    return cells


def p50(values):
    return f"{np.percentile(values, 50):.1f}" if values else "–"


def reference_of(res):
    return res["config"].get("reference")


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def table_main(personal, infovqa):
    sets = [(n, r) for n, r in (("SnapMind-Bench", personal), ("ViDoRe-InfoVQA", infovqa)) if r]
    if not sets:
        return None
    metrics = METRICS[:3]
    systems = []
    for _, r in sets:
        systems += [s for s in r["systems"] if s not in systems]
    t = Table("main", "Retrieval effectiveness on the test queries. Bold: best in column. "
              r"$\dagger$: significantly different from SnapMind (QA-RRF) "
              "(paired randomization test, Holm-corrected $p<0.05$).",
              ["System"] + [m for _ in sets for _, m in metrics] + ["p50 ms"],
              "l" + "r" * (len(metrics) * len(sets) + 1),
              group_header=[("", 1)] + [(n, len(metrics)) for n, _ in sets] + [("", 1)])
    for s in systems:
        row = [s]
        for _, r in sets:
            row += metric_cells(r, s, metrics, reference_of(r)) if s in r["systems"] \
                else [("–", False, False)] * len(metrics)
        row.append(p50(sets[0][1]["latency"].get(s, [])))
        t.add(row)
    return t


def table_metrics(res, label, caption, latency=False):
    if not res:
        return None
    ref = reference_of(res)
    header = ["Configuration"] + [m for _, m in METRICS] + (["p50 ms", "p95 ms"] if latency else [])
    t = Table(label, caption, header, "l" + "r" * (len(header) - 1))
    for s in res["systems"]:
        row = [s] + metric_cells(res, s, METRICS, ref)
        if latency:
            lat = res["latency"].get(s, [])
            row += [p50(lat), f"{np.percentile(lat, 95):.1f}" if lat else "–"]
        t.add(row)
    return t


def table_query_types(res):
    if not res or not res["per_query"]:
        return None
    types = sorted({r["query_type"] for r in res["per_query"]})
    if len(types) < 2:
        return None
    by = defaultdict(list)
    alphas = defaultdict(list)
    for r in res["per_query"]:
        by[(r["system"], r["query_type"])].append(float(r["ndcg@10"]))
        if r.get("qa_alpha"):
            alphas[(r["system"], r["query_type"])].append(float(r["qa_alpha"]))
    t = Table("qtype", "nDCG@10 by query type on SnapMind-Bench (test). Last row: mean QA-RRF "
              r"lexical weight $\alpha$ (0.5 = standard RRF).",
              ["System"] + types, "l" + "r" * len(types))
    for s in res["systems"]:
        vals = [np.mean(by[(s, ty)]) for ty in types]
        t.add([s] + [f"{v:.3f}" for v in vals])
    # alpha row: the reference system if it uses QA-RRF, else any QA-RRF system in the run
    with_alpha = [s for s in res["systems"] if any(alphas[(s, ty)] for ty in types)]
    ref = reference_of(res)
    src = ref if ref in with_alpha else (with_alpha[0] if with_alpha else None)
    if src:
        t.add([(rf"mean $\alpha$ ({src})", False, False)]
              + [f"{np.mean(alphas[(src, ty)]):.2f}" if alphas[(src, ty)] else "–" for ty in types])
    return t


def tables_cost(folder):
    folder = Path(folder)
    out = []
    if (folder / "indexing_stages.csv").exists():
        t = Table("index-cost", "Indexing cost per screenshot (seconds, CPU).",
                  ["Corpus", "Stage", "n", "mean", "p50", "p95"], "llrrrr")
        for r in read_csv(folder / "indexing_stages.csv"):
            t.add([r["corpus"], r["stage"], r["n"]] + [f"{float(r[k]):.2f}" for k in ("mean", "p50", "p95")])
        out.append(t)
    if (folder / "memory.csv").exists():
        t = Table("memory", "Peak memory and size on disk per model (each loaded in a fresh process).",
                  ["Component", "Peak RAM (MB)", "Model share (MB)", "Disk (MB)"], "lrrr")
        for r in read_csv(folder / "memory.csv"):
            share = float(r["peak_mb"]) - float(r["torch_baseline_mb"])
            disk = float(r["disk_mb"]) if r["disk_mb"] not in ("", "nan") else float("nan")
            t.add([r["component"], f"{float(r['peak_mb']):.0f}", f"{share:.0f}",
                   "–" if np.isnan(disk) else f"{disk:.0f}"])
        out.append(t)
    if (folder / "latency_scaling.csv").exists():
        rows = read_csv(folder / "latency_scaling.csv")
        systems = list(dict.fromkeys(r["system"] for r in rows))
        sizes = sorted({int(r["corpus_size"]) for r in rows})
        t = Table("scaling", "Median query latency (ms) vs. number of indexed screenshots (CPU).",
                  ["Screenshots"] + systems, "r" * (len(systems) + 1))
        for n in sizes:
            t.add([str(n)] + [f"{float(next(r['p50'] for r in rows if int(r['corpus_size']) == n and r['system'] == s)):.1f}"
                              for s in systems])
        out.append(t)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--prefix", default="final_", help="results folder prefix")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()

    R = Path(args.results)
    load = lambda name: load_result(R / f"{args.prefix}{name}")  # noqa: E731
    personal, infovqa = load("baselines"), load("infovqa")
    fields, pipeline, tradeoff = load("ablation_fields"), load("ablation_pipeline"), load("rerank_tradeoff")

    tuned = Path("config/tuned_params.json")
    tuned_note = ""
    if tuned.exists():
        t = json.loads(tuned.read_text(encoding="utf-8"))
        tuned_note = (rf" QA-RRF tuned on the dev split: $\tau={t['qa_tau']}$, "
                      rf"$\alpha\in[{t['qa_alpha_min']},{t['qa_alpha_max']}]$.")

    tables = [
        table_main(personal, infovqa),
        table_metrics(fields, "abl-fields", "Ablation of the indexed sources (full pipeline: QA-RRF + "
                      r"reranker; SnapMind-Bench test). $\dagger$: significantly different from full HSR."),
        table_metrics(pipeline, "abl-pipeline", "Ablation of retrieval stages (SnapMind-Bench test)."
                      + tuned_note, latency=True),
        table_metrics(tradeoff, "rerank", "Reranker depth and input length: effectiveness vs. "
                      "latency (SnapMind-Bench test, CPU).", latency=True),
        table_query_types(personal),
        *tables_cost(R / "cost"),
    ]
    tables = [t for t in tables if t]
    missing = [n for n, r in (("baselines", personal), ("infovqa", infovqa), ("ablation_fields", fields),
                              ("ablation_pipeline", pipeline), ("rerank_tradeoff", tradeoff)) if not r]

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    header = "% Generated by paper_tables.py; needs \\usepackage{booktabs}\n\n"
    (out / "tables.tex").write_text(header + "\n".join(t.latex() for t in tables), encoding="utf-8")
    # one file per table, so a manuscript can \input each where it belongs
    (out / "tables").mkdir(exist_ok=True)
    for t in tables:
        (out / "tables" / f"{t.label}.tex").write_text(header + t.latex(), encoding="utf-8")
    (out / "tables.md").write_text("# Paper tables (generated)\n\n" + "\n".join(t.markdown() for t in tables),
                                   encoding="utf-8")
    print(f"Wrote {len(tables)} tables to {out / 'tables.tex'} and {out / 'tables.md'}")
    if missing:
        print("Missing result folders (tables skipped): "
              + ", ".join(f"{R / (args.prefix + m)}" for m in missing))


if __name__ == "__main__":
    main()
