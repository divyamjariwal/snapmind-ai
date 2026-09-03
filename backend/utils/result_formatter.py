class ResultFormatter:
    """
    Converts Chroma documents into a clean format
    for the frontend.
    """

    @staticmethod
    def format(documents):

        results = []

        for doc in documents:

            results.append(
                {
                    "id": doc.id,

                    "rerank_score": doc.metadata.get(
                        "rerank_score",
                        0,
                    ),

                    "similarity": doc.metadata.get(
                        "similarity",
                        0,
                    ),

                    "confidence": doc.metadata.get(
                        "confidence",
                        80,
                    ),

                    "summary": doc.metadata.get(
                        "summary",
                        "",
                    ),

                    "category": doc.metadata.get(
                        "category",
                        "",
                    ),

                    "document_type": doc.metadata.get(
                        "document_type",
                        "",
                    ),

                    "importance": doc.metadata.get(
                        "importance",
                        0,
                    ),

                    "tags": doc.metadata.get(
                        "tags",
                        [],
                    ),

                    "image_path": doc.metadata.get(
                        "image_path",
                        "",
                    ),

                    "ocr_text": doc.metadata.get(
                        "ocr_text",
                        "",
                    ),

                    "image_caption": doc.metadata.get(
                        "image_caption",
                        "",
                    ),
                }
            )

        return results