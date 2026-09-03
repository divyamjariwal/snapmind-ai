from backend.vectordb.chroma_manager import ChromaManager


class SemanticRetriever:

    def __init__(self):

        self.chroma = ChromaManager()

    def search(
        self,
        query,
        k=5,
    ):

        results = self.chroma.similarity_search(
            query=query,
            k=k,
        )

        filtered = []

        for doc in results:

            if doc.metadata["similarity"] >= 45:
                filtered.append(doc)

        return filtered