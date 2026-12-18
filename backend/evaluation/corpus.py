"""
Corpus loading and field composition for the offline evaluation pipeline.

Every screenshot's metadata JSON is split into three *sources* so that the
contribution of each one can be ablated:

    ocr      -> raw EasyOCR text
    caption  -> BLIP image caption
    meta     -> schema-constrained LLM metadata
                (application, document type, topic, category, summary,
                 keywords, tags, importance, confidence)

The Hybrid Semantic Representation (HSR) is simply all three sources together,
in the same order and with the same section labels the app writes in
``MetadataManager``.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


SOURCES = ("meta", "ocr", "caption")
HSR = SOURCES

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokenizer shared by BM25 and QA-RRF."""
    return _TOKEN_RE.findall((text or "").lower())


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


@dataclass
class ScreenshotRecord:
    doc_id: str
    ocr: str
    caption: str
    meta: dict = field(default_factory=dict)
    category: str = ""
    image_path: str = ""

    def meta_text(self) -> str:
        m = self.meta
        return "\n\n".join(
            [
                f"APPLICATION:\n{m.get('application', '')}",
                f"DOCUMENT TYPE:\n{m.get('document_type', '')}",
                f"TOPIC:\n{m.get('topic', '')}",
                f"CATEGORY:\n{m.get('category', '')}",
                f"SUMMARY:\n{m.get('summary', '')}",
                f"KEYWORDS:\n{', '.join(_as_list(m.get('keywords')))}",
                f"TAGS:\n{', '.join(_as_list(m.get('tags')))}",
                f"IMPORTANCE:\n{m.get('importance', '')}/10",
                f"CONFIDENCE:\n{m.get('confidence', '')}%",
            ]
        )

    def compose(self, fields) -> str:
        """Builds the indexed text from the selected sources (HSR order)."""
        parts = []
        for source in SOURCES:
            if source not in fields:
                continue
            if source == "meta":
                parts.append(self.meta_text())
            elif source == "ocr":
                parts.append(f"OCR TEXT:\n{self.ocr}")
            elif source == "caption":
                parts.append(f"IMAGE CAPTION:\n{self.caption}")
        return "\n\n".join(parts).strip()


def load_corpus(metadata_dir="data/metadata") -> list[ScreenshotRecord]:
    records = []
    for path in sorted(Path(metadata_dir).glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta_keys = (
            "application", "document_type", "topic", "category", "summary",
            "keywords", "tags", "importance", "confidence",
        )
        records.append(
            ScreenshotRecord(
                doc_id=path.stem,
                ocr=data.get("ocr_text", "") or "",
                caption=data.get("image_caption", "") or "",
                meta={k: data.get(k) for k in meta_keys},
                category=data.get("category", "") or "",
                image_path=str(data.get("image_path", "") or "").replace("\\", "/"),
            )
        )
    if not records:
        raise FileNotFoundError(f"No metadata JSON files found in {metadata_dir}")
    return records


def fields_key(fields) -> str:
    """Canonical, order-independent name for a set of sources."""
    return "+".join(s for s in SOURCES if s in fields)
