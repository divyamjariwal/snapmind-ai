"""
Named experiment suites. Each suite produces one table in the paper.

    baselines          -> Table: SnapMind vs baseline retrieval methods (R2.7)
    ablation-fields    -> Table: contribution of OCR / caption / LLM metadata (R1.5)
    ablation-pipeline  -> Table: contribution of BM25 / dense / RRF / QA-RRF / reranker (R1.5)
    rerank-tradeoff    -> Table: reranker depth / input length vs quality and latency (R2.8)

The proposed system is ``REFERENCE``. Significance tests compare every other
system in a suite against it.

QA-RRF hyper-parameters (tau, alpha range) come from config/tuned_params.json,
written by ``python tune.py`` on the DEV split. If that file is missing, the
defaults in PipelineConfig are used.
"""

import json
from dataclasses import replace
from pathlib import Path

from backend.evaluation.pipeline import PipelineConfig


TUNED_PATH = Path("config/tuned_params.json")
_QA_KEYS = ("qa_tau", "qa_alpha_min", "qa_alpha_max")


def load_tuned():
    if TUNED_PATH.exists():
        data = json.loads(TUNED_PATH.read_text(encoding="utf-8"))
        return {k: data[k] for k in _QA_KEYS if k in data}
    return {}


REFERENCE = "SnapMind (QA-RRF)"

FULL = PipelineConfig(
    name=REFERENCE,
    fields=("meta", "ocr", "caption"),
    bm25=True, dense=True, fusion="qa-rrf", rerank=True,
    description="Proposed: HSR, BM25 + dense fused with QA-RRF, cross-encoder rerank",
)

BASELINES = [
    PipelineConfig(
        name="BM25 (OCR)", fields=("ocr",), dense=False,
        description="Lexical BM25 over raw OCR text only (keyword search)",
    ),
    PipelineConfig(
        name="BM25 (HSR)", dense=False,
        description="Lexical BM25 over the full HSR: a fair lexical baseline",
    ),
    PipelineConfig(
        name="CLIP (image)", bm25=False, dense=False, clip=True,
        description="CLIP ViT-B/32: query text matched directly to screenshot pixels",
    ),
    PipelineConfig(
        name="Dense (HSR)", bm25=False,
        description="Dense-only retrieval (MiniLM) over HSR",
    ),
    PipelineConfig(
        name="Dense + Rerank", bm25=False, rerank=True,
        description="Dense retrieval followed by cross-encoder reranking",
    ),
    PipelineConfig(
        name="Hybrid RRF", fusion="rrf",
        description="BM25 + dense with standard RRF, no reranking",
    ),
    PipelineConfig(
        name="Hybrid RRF + Rerank (v1)",
        bm25_fields=("ocr",), fusion="rrf", rerank=True,
        description="Original SnapMind: dense over HSR, BM25 over OCR, RRF, rerank",
    ),
    FULL,
]

_FIELD_SETS = {
    "OCR only": ("ocr",),
    "Caption only": ("caption",),
    "LLM metadata only": ("meta",),
    "OCR + Caption (= HSR - LLM metadata)": ("ocr", "caption"),
    "HSR - OCR": ("meta", "caption"),
    "HSR - Caption": ("meta", "ocr"),
}

ABLATION_FIELDS = [
    PipelineConfig(
        name=f"Fields: {label}", fields=fields,
        fusion="qa-rrf", rerank=True,
        description=f"Full pipeline, index built from {label}",
    )
    for label, fields in _FIELD_SETS.items()
] + [FULL]

ABLATION_PIPELINE = [
    PipelineConfig(name="Dense", bm25=False, description="Dense only"),
    PipelineConfig(name="BM25", dense=False, description="BM25 only"),
    PipelineConfig(name="Dense + BM25 (RRF)", fusion="rrf", description="Standard RRF"),
    PipelineConfig(name="Dense + BM25 (QA-RRF)", fusion="qa-rrf", description="QA-RRF, no rerank"),
    PipelineConfig(name="RRF + Rerank", fusion="rrf", rerank=True, description="Standard RRF + rerank"),
    FULL,
]

RERANK_TRADEOFF = [
    PipelineConfig(name="QA-RRF, no rerank", fusion="qa-rrf",
                   description="Fused ranking without cross-encoder"),
    PipelineConfig(name="Rerank top-10 @256 tok", fusion="qa-rrf", rerank=True,
                   rerank_depth=10, rerank_max_length=256, description="Cheapest reranking"),
    PipelineConfig(name="Rerank top-10 @512 tok", fusion="qa-rrf", rerank=True,
                   rerank_depth=10, rerank_max_length=512, description="Fewer candidates"),
    PipelineConfig(name="Rerank top-20 @256 tok", fusion="qa-rrf", rerank=True,
                   rerank_depth=20, rerank_max_length=256, description="Shorter inputs"),
    FULL,  # top-20 @512 tokens
]


def _apply_tuned(configs):
    tuned = load_tuned()
    if not tuned:
        return configs
    return [replace(c, **tuned) if c.fusion == "qa-rrf" else c for c in configs]


SUITES = {
    "baselines": _apply_tuned(BASELINES),
    "ablation-fields": _apply_tuned(ABLATION_FIELDS),
    "ablation-pipeline": _apply_tuned(ABLATION_PIPELINE),
    "rerank-tradeoff": _apply_tuned(RERANK_TRADEOFF),
}


def get_suite(name):
    if name == "all":
        seen, out = set(), []
        for configs in SUITES.values():
            for c in configs:
                if c.name not in seen:
                    seen.add(c.name)
                    out.append(c)
        return out
    if name not in SUITES:
        raise KeyError(f"Unknown suite '{name}'. Choose from: {', '.join(SUITES)} or all")
    return SUITES[name]
