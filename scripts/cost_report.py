"""
Computational-cost report (Reviewer 2.8): indexing time, query latency,
memory and disk use, and hardware.

    python scripts/cost_report.py                       # full report -> results/cost/report.md
    python scripts/cost_report.py --sample 5 --sizes 50,100 --queries 10 --rerank-queries 3   # quick check

Sections
    1. Environment / hardware
    2. Indexing cost per screenshot, per stage
         * OCR + caption timed on a sample of your own screenshots
         * OCR + caption + LLM (+ tokens) from data/vidore/<subset>/ingest_timing.csv
         * embedding + BM25 build, from the scaling run
    3. Peak memory per model (each loaded in a fresh subprocess) + model size on disk
    4. Disk footprint of the stored data and indexes
    5. Query latency vs corpus size (+ chart in assets/latency_scaling.png)

Measure on an otherwise idle machine: the script refuses to run while another
evaluate.py / ingest_vidore.py process is running (override with --force).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for `backend`

import argparse
import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import backend.evaluation.pipeline as P
from backend.evaluation.corpus import load_corpus
from backend.evaluation.evaluator import _environment
from backend.evaluation.pipeline import EvalPipelineFactory, PipelineConfig


ROOT = Path(__file__).resolve().parents[1]
HEAVY_SCRIPTS = ("evaluate.py", "ingest_vidore.py", "tune.py")

SCALING_SYSTEMS = [
    PipelineConfig(name="BM25", dense=False),
    PipelineConfig(name="Dense", bm25=False),
    PipelineConfig(name="Hybrid QA-RRF", fusion="qa-rrf"),
    PipelineConfig(name="QA-RRF + Rerank", fusion="qa-rrf", rerank=True),
]

# Validated default categorical slots 1-4, chart chrome tokens (light mode).
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def busy_processes():
    try:
        import psutil
    except ImportError:
        return []
    me, found = os.getpid(), []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        cmd = " ".join(proc.info.get("cmdline") or [])
        if proc.info["pid"] != me and any(s in cmd for s in HEAVY_SCRIPTS):
            found.append(f"{proc.info['pid']}: {cmd[-90:]}")
    return found


def stats(values):
    v = np.asarray(values, float)
    if v.size == 0:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan")}
    return {"n": int(v.size), "mean": float(v.mean()),
            "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}


def dir_size(path):
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def mb(nbytes):
    return nbytes / 1e6


def load_query_texts(limit):
    for name in ("eval_queries_snapmind.json",
                 "eval_queries_infovqa.json"):
        if Path(name).exists():
            items = json.loads(Path(name).read_text(encoding="utf-8"))
            texts = [x["query"] for x in items]
            random.Random(0).shuffle(texts)
            return texts[:limit], name
    raise SystemExit("No query file found for the latency run.")


def all_records():
    records = load_corpus("data/metadata")
    sources = {"personal": len(records)}
    for meta_dir in sorted(Path("data/vidore").glob("*/metadata")):
        if any(meta_dir.glob("*.json")):
            extra = load_corpus(meta_dir)
            records += extra
            sources[meta_dir.parent.name] = len(extra)
    return records, sources


# ---------------------------------------------------------------------------
# 2. indexing cost
# ---------------------------------------------------------------------------
def time_personal_sample(n):
    from backend.ingestion.image_caption import ImageCaptioner
    from backend.ingestion.ocr import OCRProcessor

    paths = [r.image_path for r in load_corpus("data/metadata") if Path(r.image_path).exists()]
    random.Random(42).shuffle(paths)
    paths = paths[: n + 1]
    if len(paths) < 2:
        return None
    ocr, cap = OCRProcessor(), ImageCaptioner()
    ocr.extract_text(paths[0])          # warm-up, not counted
    cap.generate(paths[0])
    rows = []
    for p in paths[1:]:
        t0 = time.perf_counter()
        ocr.extract_text(p)
        t_ocr = time.perf_counter() - t0
        t0 = time.perf_counter()
        cap.generate(p)
        rows.append({"ocr": t_ocr, "caption": time.perf_counter() - t0})
    return rows


def read_ingest_timing():
    out = {}
    for f in sorted(Path("data/vidore").glob("*/ingest_timing.csv")):
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            out[f.parent.name] = rows
    return out


# ---------------------------------------------------------------------------
# 3. memory per component (fresh subprocess each)
# ---------------------------------------------------------------------------
_PEAK = """
import json, os, sys, time
sys.path.insert(0, os.getcwd())
import psutil
def peak_mb():
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", None) and info.peak_wset / 1e6 or info.rss / 1e6
import torch
base = psutil.Process().memory_info().rss / 1e6
t0 = time.perf_counter()
IMG = sys.argv[1]
{code}
print("RESULT" + json.dumps({{"peak_mb": peak_mb(), "torch_baseline_mb": base,
                              "seconds": time.perf_counter() - t0}}))
"""

COMPONENTS = {
    "EasyOCR (detection + recognition)":
        "from backend.ingestion.ocr import OCRProcessor; OCRProcessor().extract_text(IMG)",
    "BLIP-base captioner":
        "from backend.ingestion.image_caption import ImageCaptioner; ImageCaptioner().generate(IMG)",
    "MiniLM-L6 embedder":
        "from sentence_transformers import SentenceTransformer\n"
        "SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')"
        ".encode(['a screenshot of some text ' * 40] * 32)",
    "bge-reranker-base (20 pairs @512)":
        "from backend.retrieval.reranker import Reranker\n"
        "Reranker().score_batch('query', ['document text ' * 300] * 20)",
    "CLIP ViT-B/32":
        "from transformers import CLIPModel, CLIPProcessor\nfrom PIL import Image\n"
        "m = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').eval()\n"
        "p = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')\n"
        "with torch.no_grad(): m.get_image_features(**p(images=[Image.open(IMG).convert('RGB')], return_tensors='pt'))",
}

MODEL_REPOS = {
    "BLIP-base captioner": "Salesforce/blip-image-captioning-base",
    "MiniLM-L6 embedder": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-reranker-base (20 pairs @512)": "BAAI/bge-reranker-base",
    "CLIP ViT-B/32": "openai/clip-vit-base-patch32",
}


def model_sizes():
    sizes = {}
    try:
        from huggingface_hub import scan_cache_dir
        repos = {r.repo_id: r.size_on_disk for r in scan_cache_dir().repos}
    except Exception:  # noqa: BLE001
        repos = {}
    for comp, repo in MODEL_REPOS.items():
        if repo in repos:
            sizes[comp] = mb(repos[repo])
    easyocr_dir = Path.home() / ".EasyOCR" / "model"
    if easyocr_dir.exists():
        sizes["EasyOCR (detection + recognition)"] = mb(dir_size(easyocr_dir))
    return sizes


def measure_memory(image):
    results = {}
    for name, code in COMPONENTS.items():
        script = _PEAK.format(code=code)
        proc = subprocess.run(
            [sys.executable, "-c", script, image], cwd=ROOT, capture_output=True, text=True,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "TRANSFORMERS_VERBOSITY": "error"},
        )
        line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
        if line:
            results[name] = json.loads(line[len("RESULT"):])
            print(f"  {name}: peak {results[name]['peak_mb']:.0f} MB")
        else:
            print(f"  {name}: failed\n{proc.stderr[-500:]}")
    return results


# ---------------------------------------------------------------------------
# 5. latency vs corpus size
# ---------------------------------------------------------------------------
def scaling(records, sizes, queries, rerank_queries):
    rows, index_rows = [], []
    shared_models, shared_rerankers = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        P.CACHE_DIR = Path(tmp)   # fresh embeddings: real indexing time, no cache pollution
        for size in sizes:
            subset = random.Random(size).sample(records, size)
            factory = EvalPipelineFactory(subset)
            factory._models, factory._rerankers = shared_models, shared_rerankers
            print(f"  corpus {size}")
            for config in SCALING_SYSTEMS:
                pipeline = factory.build(config)
                qs = queries[:rerank_queries] if config.rerank else queries
                for q in queries[-3:]:            # warm-up, not counted
                    pipeline.search(q)
                times = [pipeline.search(q).timings["total"] * 1000 for q in qs]
                s = stats(times)
                rows.append({"corpus_size": size, "system": config.name, **s})
                print(f"    {config.name:16} p50 {s['p50']:8.1f} ms  p95 {s['p95']:8.1f} ms  (n={s['n']})")
            dense = next(v for k, v in factory.index_stats.items() if k.startswith("embed["))
            bm25 = next(v for k, v in factory.index_stats.items() if k.startswith("bm25["))
            emb_bytes = factory.dense_index(P.HSR, P.DEFAULT_DENSE_MODEL).emb.nbytes
            index_rows.append({"corpus_size": size, "embed_seconds": dense,
                               "embed_ms_per_doc": dense / size * 1000,
                               "bm25_build_seconds": bm25, "embedding_matrix_mb": mb(emb_bytes)})
    P.CACHE_DIR = Path("data/eval_cache")
    return rows, index_rows


def plot_scaling(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    systems = [c.name for c in SCALING_SYSTEMS]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    fig.patch.set_facecolor("#ffffff")
    ends = []
    for i, name in enumerate(systems):
        pts = sorted((r["corpus_size"], r["p50"]) for r in rows if r["system"] == name)
        if not pts:
            continue
        x, y = zip(*pts)
        ax.plot(x, y, color=SERIES_COLORS[i], lw=2, marker=MARKERS[i], ms=6.5,
                markeredgecolor="#ffffff", markeredgewidth=1.2, label=name, zorder=3)
        ends.append([np.log10(max(y[-1], 1e-3)), name, x[-1]])

    # Direct labels at line ends, nudged apart in log space so they never collide.
    ends.sort()
    for j in range(1, len(ends)):
        ends[j][0] = max(ends[j][0], ends[j - 1][0] + 0.22)
    for logy, name, x_end in ends:
        ax.annotate(name, xy=(x_end, 10 ** logy), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK)

    ax.set_yscale("log")
    ax.set_xlabel("Screenshots in the index", color=INK_2, fontsize=9)
    ax.set_ylabel("Median query latency (ms, log scale)", color=INK_2, fontsize=9)
    ax.set_title("Query latency vs. corpus size (CPU)", color=INK, fontsize=11, loc="left", pad=10)
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8.5)
    xs = sorted({r["corpus_size"] for r in rows})
    ax.set_xticks(xs)
    ax.set_xlim(min(xs) - (max(xs) - min(xs)) * 0.04 - 1, max(xs) * 1.28)
    # Every line is named at its end (plus a distinct marker), so no legend is needed.
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/cost")
    ap.add_argument("--chart", default="assets/latency_scaling.png")
    ap.add_argument("--sample", type=int, default=20, help="personal screenshots timed for OCR + caption")
    ap.add_argument("--sizes", default="100,250,500,all", help="corpus sizes for the latency run")
    ap.add_argument("--queries", type=int, default=50)
    ap.add_argument("--rerank-queries", type=int, default=15, help="queries timed for the reranked system")
    ap.add_argument("--skip-memory", action="store_true")
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--force", action="store_true", help="run even if other heavy jobs are running")
    args = ap.parse_args()

    busy = busy_processes()
    if busy and not args.force:
        raise SystemExit("Other heavy jobs are running; timings would be distorted:\n  "
                         + "\n  ".join(busy) + "\nWait for them or pass --force.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Computational cost report", ""]
    if busy:
        md += ["> **Warning:** measured while other heavy jobs were running. "
               "Timings are inflated; re-run on an idle machine for the paper.", ""]

    # 1. environment
    env = _environment()
    md += ["## 1. Hardware and software", ""] + [f"- {k}: {v}" for k, v in env.items()] + [""]

    # 2. indexing cost
    print("[2] indexing cost")
    md += ["## 2. Indexing cost per screenshot", "",
           "| Corpus | Stage | n | mean (s) | p50 (s) | p95 (s) |", "|---|---|---:|---:|---:|---:|"]
    stage_rows = []
    if not args.skip_sample:
        sample = time_personal_sample(args.sample)
        if sample:
            for stage in ("ocr", "caption"):
                s = stats([r[stage] for r in sample])
                stage_rows.append({"corpus": "personal (sample)", "stage": stage, **s})
    llm_notes = []
    for subset, rows in read_ingest_timing().items():
        for stage in ("ocr", "caption", "llm"):
            s = stats([float(r[f"{stage}_seconds"]) for r in rows])
            stage_rows.append({"corpus": subset, "stage": stage, **s})
        tin = [float(r["input_tokens"]) for r in rows if r.get("input_tokens")]
        tout = [float(r["output_tokens"]) for r in rows if r.get("output_tokens")]
        if tin:
            llm_notes.append(f"- {subset}: LLM `{rows[0]['llm_model']}`, mean "
                             f"{np.mean(tin):.0f} input + {np.mean(tout):.0f} output tokens per screenshot "
                             f"({len(rows)} screenshots)")
    for r in stage_rows:
        md.append(f"| {r['corpus']} | {r['stage']} | {r['n']} | {r['mean']:.2f} | "
                  f"{r['p50']:.2f} | {r['p95']:.2f} |")
    write_csv(out / "indexing_stages.csv", stage_rows)
    md += [""] + llm_notes + [""]

    # 3. memory
    if not args.skip_memory:
        print("[3] memory per component")
        image = next(r.image_path for r in load_corpus("data/metadata") if Path(r.image_path).exists())
        mem = measure_memory(image)
        sizes = model_sizes()
        md += ["## 3. Memory per model (fresh process each)", "",
               "| Component | Peak RAM (MB) | Over torch baseline (MB) | Load + 1 call (s) | Size on disk (MB) |",
               "|---|---:|---:|---:|---:|"]
        mem_rows = []
        for name, m in mem.items():
            disk = sizes.get(name, float("nan"))
            md.append(f"| {name} | {m['peak_mb']:.0f} | {m['peak_mb'] - m['torch_baseline_mb']:.0f} | "
                      f"{m['seconds']:.1f} | {disk:.0f} |")
            mem_rows.append({"component": name, **m, "disk_mb": disk})
        write_csv(out / "memory.csv", mem_rows)
        md += ["", "Peak RAM includes the Python + PyTorch runtime "
               "(see the baseline column for the model's own share).", ""]

    # 4. disk
    records, sources = all_records()
    n_personal = sources["personal"]
    md += ["## 4. Disk footprint", "", "| Item | Size (MB) | Per screenshot (KB) |", "|---|---:|---:|"]
    for label, path, n in [
        ("Screenshots (personal)", "data/screenshots", n_personal),
        ("Metadata JSON incl. HSR (personal)", "data/metadata", n_personal),
        ("ChromaDB index (personal)", "data/chroma_db", n_personal),
    ]:
        size = dir_size(path)
        md.append(f"| {label} | {mb(size):.1f} | {size / max(n, 1) / 1e3:.1f} |")
    md += [""]

    # 5. scaling
    print("[5] latency vs corpus size")
    total = len(records)
    sizes = sorted({total if s == "all" else min(int(s), total) for s in args.sizes.split(",")})
    queries, qsource = load_query_texts(args.queries)
    lat_rows, idx_rows = scaling(records, sizes, queries, args.rerank_queries)
    write_csv(out / "latency_scaling.csv", lat_rows)
    write_csv(out / "index_scaling.csv", idx_rows)
    plot_scaling(lat_rows, Path(args.chart))

    systems = [c.name for c in SCALING_SYSTEMS]
    md += ["## 5. Query latency vs corpus size (ms)", "",
           f"Corpus: {', '.join(f'{k} {v}' for k, v in sources.items())} screenshots. "
           f"Queries from `{qsource}` ({len(queries)} per system; "
           f"{min(args.rerank_queries, len(queries))} for the reranked system). Warm cache, "
           f"3 warm-up queries excluded. Rerank = top-20 candidates, 512 tokens.", "",
           "| Corpus size | " + " | ".join(f"{s} p50 / p95" for s in systems) + " |",
           "|---:|" + "---:|" * len(systems)]
    for size in sizes:
        cells = []
        for s in systems:
            r = next(x for x in lat_rows if x["corpus_size"] == size and x["system"] == s)
            cells.append(f"{r['p50']:.1f} / {r['p95']:.1f}")
        md.append(f"| {size} | " + " | ".join(cells) + " |")
    md += ["", f"![Latency vs corpus size]({Path(os.path.relpath(args.chart, out)).as_posix()})", "",
           "### Index build (dense embeddings + BM25)", "",
           "| Corpus size | Embedding (s) | ms / screenshot | BM25 build (s) | Embedding matrix (MB) |",
           "|---:|---:|---:|---:|---:|"]
    for r in idx_rows:
        md.append(f"| {r['corpus_size']} | {r['embed_seconds']:.1f} | {r['embed_ms_per_doc']:.1f} | "
                  f"{r['bm25_build_seconds']:.3f} | {r['embedding_matrix_mb']:.2f} |")
    md += [""]

    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nReport written to {out / 'report.md'}  |  chart: {args.chart}")


if __name__ == "__main__":
    main()
