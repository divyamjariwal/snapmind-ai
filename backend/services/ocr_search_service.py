from backend.retrieval.bm25_retriever import BM25Retriever
from backend.utils.timer import Timer
from backend.utils.evaluation_logger import EvaluationLogger

class OCRSearchService:

    def __init__(self):

        self.retriever = BM25Retriever()
        self.logger = EvaluationLogger()

    def search(
        self,
        query,
        k=5,
    ):
        
        timer = Timer()
        timer.start_timer()

        results = self.retriever.search(
            query=query,
            k=k,
        )

        formatted = []

        for doc in results:

            formatted.append(
                {
                    "id": doc.id,
                    "summary": doc.metadata["summary"],
                    "image_path": doc.metadata["image_path"],
                    "ocr_text": doc.metadata["ocr_text"],
                    "document_type": doc.metadata["document_type"],
                    "category": doc.metadata["category"],
                    "tags": doc.metadata["tags"],
                    "importance": doc.metadata["importance"],
                    "confidence": doc.metadata["confidence"],
                    "similarity": round(
                        doc.metadata.get("bm25_score", 0),
                        2,
                    ),
                }
            )

        search_time = timer.stop_timer()

        retrieved_ids = [
            result["id"]
            for result in formatted
        ]

        self.logger.log(
            method="OCR",
            query=query,
            results=len(formatted),
            search_time=search_time,
            retrieved_ids=retrieved_ids,
        )

        return {
            "results": formatted,
            "search_time": search_time,
        }