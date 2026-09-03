from backend.vectordb.chroma_manager import ChromaManager
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.rank_fusion import ReciprocalRankFusion

class Retriever:
    """
    Retrieves relevant screenshots from ChromaDB.
    """

    def __init__(self):

        self.chroma = ChromaManager()
        self.bm25 = BM25Retriever()
        self.fusion = ReciprocalRankFusion()

    def search(
        self,
        query: str,
        k: int = 5,
    ):

        semantic_results = self.chroma.similarity_search(
            query=query,
            k=k,
        )

        bm25_results = self.bm25.search(
            query=query,
            k=k,
        )

        final_results = self.fusion.fuse(
            semantic_results=semantic_results,
            bm25_results=bm25_results,
            top_k=k,
        )

        return final_results