from backend.retrieval.semantic_retriever import SemanticRetriever
from backend.utils.result_formatter import ResultFormatter
from backend.utils.timer import Timer
from backend.utils.evaluation_logger import EvaluationLogger


class SemanticSearchService:
    """
    Pure Semantic Search
    (No Query Expansion, No LLM Reranker)
    """

    def __init__(self):

        self.retriever = SemanticRetriever()
        self.logger = EvaluationLogger()

    def search(
        self,
        query: str,
        k: int = 5,
    ):

        timer = Timer()
        timer.start_timer()

        documents = self.retriever.search(
            query=query,
            k=k,
        )

        search_time = timer.stop_timer()

        formatted = ResultFormatter.format(documents)

        print("Formatted Results:", len(formatted))
        print(formatted)

        retrieved_ids = [
            doc.metadata["id"]
            for doc in documents
        ]

        self.logger.log(
            method="Semantic",
            query=query,
            results=len(formatted),
            search_time=search_time,
            retrieved_ids=retrieved_ids,
        )

        return {
            "results": formatted,
            "search_time": search_time,
        }