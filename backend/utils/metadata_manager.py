import json
from pathlib import Path


class MetadataManager:
    """
    Saves metadata generated for every screenshot.
    """

    def __init__(self, metadata_dir="data/metadata"):

        self.metadata_dir = Path(metadata_dir)

        self.metadata_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def save(
        self,
        image_path,
        ocr_text,
        image_caption,
        metadata,
    ):

        metadata_path = (
            self.metadata_dir
            / f"{Path(image_path).stem}.json"
        )

        # -----------------------------
        # Hybrid Semantic Representation (HSR)
        # -----------------------------
        semantic_representation = f"""
APPLICATION:
{metadata.application}

DOCUMENT TYPE:
{metadata.document_type}

TOPIC:
{metadata.topic}

CATEGORY:
{metadata.category}

SUMMARY:
{metadata.summary}

KEYWORDS:
{", ".join(metadata.keywords)}

TAGS:
{", ".join(metadata.tags)}

IMPORTANCE:
{metadata.importance}/10

CONFIDENCE:
{metadata.confidence}%

OCR TEXT:
{ocr_text}

IMAGE CAPTION:
{image_caption}
""".strip()

        data = {

            "image_path": str(image_path),

            "ocr_text": ocr_text,

            "image_caption": image_caption,

            "application": metadata.application,

            "document_type": metadata.document_type,

            "topic": metadata.topic,

            "summary": metadata.summary,

            "category": metadata.category,

            "importance": metadata.importance,

            "confidence": metadata.confidence,

            "keywords": metadata.keywords,

            "tags": metadata.tags,

            "action_items": metadata.action_items,

            "semantic_representation": semantic_representation,

            # keeping this so the remaining code doesn't break
            "search_text": semantic_representation,
        }

        with open(
            metadata_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
            )
        
        return metadata_path