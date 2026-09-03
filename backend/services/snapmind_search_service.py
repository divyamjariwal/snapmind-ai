from backend.retrieval.retriever import Retriever
from backend.retrieval.reranker import Reranker
from backend.utils.result_formatter import ResultFormatter
from backend.utils.timer import Timer
from backend.utils.evaluation_logger import EvaluationLogger

class SearchService:
    """
    Handles screenshot search operations.
    """

    def __init__(self):

        self.retriever = Retriever()
        self.reranker = Reranker()

        self.logger = EvaluationLogger()

    def search(
        self,
        query: str,
        k: int = 5,
    ):
        timer = Timer()
        timer.start_timer()

        candidate_k = max(k * 4, 20)

        documents = self.retriever.search(
            query=query,
            k=candidate_k,
        )

        print(f"Retrieved Documents: {len(documents)}")

        for doc in documents:

            document = f"""
            Summary:
            {doc.metadata.get("summary","")}

            Category:
            {doc.metadata.get("category","")}

            Document Type:
            {doc.metadata.get("document_type","")}

            Tags:
            {", ".join(doc.metadata.get("tags", []))}

            OCR Text:
            {doc.metadata.get("ocr_text","")}

            Image Caption:
            {doc.metadata.get("image_caption","")}

            Content:
            {doc.page_content}
            """

            score = self.reranker.score(
                query=query,
                document=document,
            )

            doc.metadata["rerank_score"] = score

        documents.sort(
            key=lambda x: (
                x.metadata["rerank_score"],
                x.metadata.get("similarity", 0),
            ),
            reverse=True,
        )
        documents = documents[:k]


        search_time = timer.stop_timer()

        formatted = ResultFormatter.format(documents)

        retrieved_ids = [
            result["id"]
            for result in formatted
        ]

        self.logger.log(
            method="SnapMind",
            query=query,
            results=len(formatted),
            search_time=search_time,
            retrieved_ids=retrieved_ids,
        )

        return {
            "results": formatted,
            "search_time": search_time,
        }