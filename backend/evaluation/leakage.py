"""
Query-leakage audit.

The original evaluation queries were built from each screenshot's
LLM-generated keywords. Those keywords are also part of the HSR that the
dense and hybrid systems index, so those systems were partly searching for
their own metadata. This audit measures how much of each query's wording
appears in each source of its relevant screenshots:

    coverage(source) = share of query tokens found in that source's text

High LLM-metadata coverage combined with low OCR coverage is the leakage
signature. Run it on any query set (e.g. the new human-written queries) to
show in the paper that the bias is gone.
"""

import numpy as np

from backend.evaluation.corpus import SOURCES, tokenize


_STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "in", "on", "for", "to", "with",
    "my", "me", "i", "is", "it", "that", "this", "from", "about", "at", "by",
}


def audit(queries, records):
    by_id = {r.doc_id: r for r in records}
    coverage = {s: [] for s in SOURCES}
    meta_not_ocr = 0
    counted = 0

    for q in queries:
        tokens = [t for t in tokenize(q.text) if t not in _STOPWORDS]
        docs = [by_id[d] for d in q.relevant if d in by_id]
        if not tokens or not docs:
            continue
        counted += 1
        per_source = {}
        for s in SOURCES:
            vocab = set()
            for d in docs:
                vocab.update(tokenize(d.compose((s,))))
            per_source[s] = sum(t in vocab for t in tokens) / len(tokens)
            coverage[s].append(per_source[s])
        if per_source["meta"] == 1.0 and per_source["ocr"] < 1.0:
            meta_not_ocr += 1

    return {
        "queries_audited": counted,
        "mean_token_coverage": {s: float(np.mean(v)) if v else 0.0 for s, v in coverage.items()},
        "fully_in_llm_metadata_not_in_ocr": meta_not_ocr / counted if counted else 0.0,
    }


def format_audit(result):
    cov = result["mean_token_coverage"]
    lines = [
        "## Query-leakage audit",
        "",
        f"Queries audited: {result['queries_audited']}",
        "",
        "| Source of relevant screenshot | Mean share of query tokens found |",
        "|---|---:|",
        f"| LLM metadata | {cov['meta']:.3f} |",
        f"| OCR text | {cov['ocr']:.3f} |",
        f"| Image caption | {cov['caption']:.3f} |",
        "",
        "Queries whose every token is in the LLM metadata but not all in the OCR text: "
        f"**{result['fully_in_llm_metadata_not_in_ocr']:.1%}**",
        "",
        "> High LLM-metadata coverage alongside low OCR coverage means the queries "
        "favour systems that index the LLM metadata.",
    ]
    return "\n".join(lines)
