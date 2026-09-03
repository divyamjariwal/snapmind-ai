import json
from pathlib import Path

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self):

        self.metadata_dir = Path("data/metadata")

        self.documents = []
        self.corpus = []

        self._load_documents()

    def _load_documents(self):

        self.documents.clear()
        self.corpus.clear()

        for file in self.metadata_dir.glob("*.json"):

            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Store document ID
            data["id"] = file.stem

            text = data["ocr_text"].lower()

            self.documents.append(data)

            self.corpus.append(text.split())

        self.bm25 = BM25Okapi(self.corpus)

    def search(
        self,
        query,
        k=5,
    ):

        tokens = query.lower().split()

        scores = self.bm25.get_scores(tokens)

        ranked = sorted(
            zip(self.documents, scores),
            key=lambda x: x[1],
            reverse=True,
        )

        results = []

        for data, score in ranked[:k]:

            doc = Document(
                page_content=data["ocr_text"],
                metadata=data,
                id=data["id"],
            )

            doc.metadata["bm25_score"] = float(score)

            results.append(doc)

        return results