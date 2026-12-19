"""
Ingest a ViDoRe benchmark subset through the SnapMind pipeline.

ViDoRe (Visual Document Retrieval benchmark) ships real document and
infographic images, each with a human-written question. The question becomes
the query and its own image is the relevant document (grade 2).

Two resumable stages (re-running skips finished work):

    1. vision : save image -> EasyOCR -> BLIP caption   (CPU-heavy, no API)
    2. llm    : Groq LLM metadata -> metadata JSON (HSR) (API, rate-limited)

The script also writes:
    data/vidore/<subset>/metadata/*.json   corpus for evaluate.py --metadata-dir
    eval_queries_<subset>.json             query set for evaluate.py --dataset
    data/vidore/<subset>/ingest_timing.csv per-image stage times + LLM tokens

Usage
-----
    python scripts/ingest_vidore.py --limit 500                   # both stages
    python scripts/ingest_vidore.py --stage vision --limit 500    # OCR + captions only (overnight)
    python scripts/ingest_vidore.py --stage llm                   # LLM stage, resumes on re-run
    python scripts/ingest_vidore.py --stage queries               # rebuild the query file only

Groq free tier: each image is one LLM call of about 1-2k tokens. If the daily
token limit is hit the script stops cleanly; run it again the next day.
GROQ_MODEL in .env (or --model) selects the model, e.g. openai/gpt-oss-20b.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for `backend`

import argparse
import csv
import io
import json
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image


SUBSETS = {
    "infovqa": "vidore/infovqa_test_subsampled",
    "docvqa": "vidore/docvqa_test_subsampled",
    "arxivqa": "vidore/arxivqa_test_subsampled",
}
PARQUET = "data/test-00000-of-00001.parquet"


def paths(subset):
    root = Path("data/vidore") / subset
    return {
        "root": root,
        "raw": root.parent / f"{subset}_raw",
        "images": root / "screenshots",
        "staging": root / "staging",
        "metadata": root / "metadata",
        "timing": root / "ingest_timing.csv",
        "queries": Path(f"eval_queries_{subset}.json"),
    }


def load_rows(subset, limit, seed):
    p = paths(subset)
    parquet = hf_hub_download(SUBSETS[subset], PARQUET, repo_type="dataset", local_dir=p["raw"])
    table = pq.read_table(parquet, columns=["questionId", "query", "image"])
    order = list(range(table.num_rows))
    random.Random(seed).shuffle(order)
    order = sorted(order[:limit])  # deterministic sample, original order
    return table, order


def doc_id(subset, question_id):
    return f"{subset}_{question_id}"


# ---------------------------------------------------------------------------
# stage 1: OCR + caption
# ---------------------------------------------------------------------------
def stage_vision(subset, table, order, max_side):
    from backend.ingestion.image_caption import ImageCaptioner
    from backend.ingestion.ocr import OCRProcessor

    p = paths(subset)
    for key in ("images", "staging"):
        p[key].mkdir(parents=True, exist_ok=True)

    todo = []
    for i in order:
        qid = table["questionId"][i].as_py()
        if not (p["staging"] / f"{doc_id(subset, qid)}.json").exists():
            todo.append(i)
    print(f"[vision] {len(order) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return

    ocr, captioner = OCRProcessor(), ImageCaptioner()
    started = time.perf_counter()
    for n, i in enumerate(todo, 1):
        qid = table["questionId"][i].as_py()
        did = doc_id(subset, qid)
        image = Image.open(io.BytesIO(table["image"][i].as_py()["bytes"])).convert("RGB")
        original_size = image.size
        # Very tall infographics make EasyOCR on CPU extremely slow; cap the long side.
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side))
        image_path = p["images"] / f"{did}.png"
        image.save(image_path)

        t0 = time.perf_counter()
        ocr_text = ocr.extract_text(image_path)
        t_ocr = time.perf_counter() - t0

        t0 = time.perf_counter()
        caption = captioner.generate(str(image_path))
        t_cap = time.perf_counter() - t0

        (p["staging"] / f"{did}.json").write_text(json.dumps({
            "doc_id": did,
            "question_id": qid,
            "image_path": str(image_path),
            "original_size": original_size,
            "processed_size": image.size,
            "ocr_text": ocr_text,
            "image_caption": caption,
            "ocr_seconds": t_ocr,
            "caption_seconds": t_cap,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        elapsed = time.perf_counter() - started
        eta = elapsed / n * (len(todo) - n) / 60
        print(f"[vision] {n}/{len(todo)} {did}  ocr {t_ocr:.1f}s  caption {t_cap:.1f}s  "
              f"(ETA {eta:.0f} min)")


# ---------------------------------------------------------------------------
# stage 2: LLM metadata
# ---------------------------------------------------------------------------
def _is_rate_limit(err):
    text = str(err).lower()
    return "429" in text or "rate limit" in text or "rate_limit" in text


def _is_daily_limit(err):
    text = str(err).lower()
    return "per day" in text or "tokens per day" in text or "requests per day" in text or "(tpd)" in text or "(rpd)" in text


def _is_fatal(err):
    """Wrong model / key / permissions: retrying cannot help."""
    text = str(err)
    return any(f"Error code: {c}" in text for c in ("400", "401", "403", "404"))


def stage_llm(subset, model, max_ocr_chars, min_interval):
    from backend.llm.groq_client import GroqClient
    from backend.llm.prompt_templates import SCREENSHOT_ANALYZER_PROMPT, parser
    from backend.utils.metadata_manager import MetadataManager

    p = paths(subset)
    staged = sorted(p["staging"].glob("*.json"))
    todo = [s for s in staged if not (p["metadata"] / s.name).exists()]
    print(f"[llm] {len(staged) - len(todo)} done, {len(todo)} to do")
    if not todo:
        return

    client = GroqClient(model)
    chain = SCREENSHOT_ANALYZER_PROMPT | client.get_llm()
    manager = MetadataManager(p["metadata"])
    print(f"[llm] model: {client.model_name}")

    for n, s in enumerate(todo, 1):
        item = json.loads(s.read_text(encoding="utf-8"))
        ocr_for_llm = item["ocr_text"][:max_ocr_chars]
        for attempt in range(6):
            t0 = time.perf_counter()
            try:
                msg = chain.invoke({"ocr_text": ocr_for_llm, "image_caption": item["image_caption"]})
                metadata = parser.parse(msg.content)
                break
            except Exception as err:  # noqa: BLE001
                if _is_daily_limit(err):
                    print(f"[llm] daily limit reached after {n - 1} images; re-run later to resume.")
                    return
                if _is_fatal(err):
                    raise SystemExit(f"[llm] fatal API error, not retrying: {str(err)[:300]}")
                wait = 20 * (attempt + 1) if _is_rate_limit(err) else 5
                print(f"[llm] {item['doc_id']} attempt {attempt + 1} failed: {str(err)[:120]} -> retry in {wait}s")
                time.sleep(wait)
        else:
            print(f"[llm] giving up on {item['doc_id']}")
            continue
        t_llm = time.perf_counter() - t0
        usage = getattr(msg, "usage_metadata", None) or {}

        # MetadataManager stores the FULL OCR text; only the LLM input is capped.
        manager.save(
            image_path=item["image_path"],
            ocr_text=item["ocr_text"],
            image_caption=item["image_caption"],
            metadata=metadata,
        )
        _append_timing(p["timing"], {
            "doc_id": item["doc_id"],
            "width": item["processed_size"][0],
            "height": item["processed_size"][1],
            "ocr_seconds": round(item["ocr_seconds"], 3),
            "caption_seconds": round(item["caption_seconds"], 3),
            "llm_seconds": round(t_llm, 3),
            "llm_model": client.model_name,
            "input_tokens": usage.get("input_tokens", ""),
            "output_tokens": usage.get("output_tokens", ""),
            "ocr_chars": len(item["ocr_text"]),
            "ocr_chars_sent_to_llm": len(ocr_for_llm),
        })
        print(f"[llm] {n}/{len(todo)} {item['doc_id']}  {t_llm:.1f}s  "
              f"tokens {usage.get('total_tokens', '?')}")
        sleep = min_interval - (time.perf_counter() - t0)
        if sleep > 0:
            time.sleep(sleep)


def _append_timing(path, row):
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# query file
# ---------------------------------------------------------------------------
def write_queries(subset, table):
    p = paths(subset)
    done = {f.stem for f in p["metadata"].glob("*.json")}
    queries = []
    for i in range(table.num_rows):
        qid = table["questionId"][i].as_py()
        did = doc_id(subset, qid)
        if did in done:
            queries.append({
                "qid": did,
                "query": table["query"][i].as_py(),
                "query_type": "question",
                "relevant": {did: 2},
            })
    p["queries"].write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[queries] wrote {len(queries)} queries to {p['queries']} "
          f"(corpus: {p['metadata']})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subset", default="infovqa", choices=list(SUBSETS))
    ap.add_argument("--stage", default="all", choices=["all", "vision", "llm", "queries"])
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-side", type=int, default=2000, help="cap the long image side before OCR")
    ap.add_argument("--model", default=None, help="Groq model (default: GROQ_MODEL or openai/gpt-oss-120b)")
    ap.add_argument("--max-ocr-chars", type=int, default=2500, help="OCR characters sent to the LLM")
    ap.add_argument("--min-interval", type=float, default=2.5, help="min seconds between LLM calls")
    args = ap.parse_args()

    table, order = load_rows(args.subset, args.limit, args.seed)
    if args.stage in ("all", "vision"):
        stage_vision(args.subset, table, order, args.max_side)
    if args.stage in ("all", "llm"):
        stage_llm(args.subset, args.model, args.max_ocr_chars, args.min_interval)
    write_queries(args.subset, table)


if __name__ == "__main__":
    main()
