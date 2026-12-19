from langchain_chroma import Chroma

from backend.embeddings.embedding_manager import EmbeddingManager


class ChromaManager:
    """
    Handles all interactions with ChromaDB.
    """

    def __init__(self):

        self.embedding_model = EmbeddingManager().embedding_model

        self.db = Chroma(
            persist_directory="data/chroma_db",
            embedding_function=self.embedding_model,
        )

    def add_document(
        self,
        text: str,
        metadata: dict,
        document_id: str,
    ):
        metadata["id"] = document_id
        # ChromaDB rejects empty lists as metadata values; drop them
        metadata = {k: v for k, v in metadata.items() if v != []}

        self.db.add_texts(
            texts=[text],
            metadatas=[metadata],
            ids=[document_id],
        )

    def similarity_search(
        self,
        query: str,
        k: int = 5,
    ):

        results = self.db.similarity_search_with_score(
            query=query,
            k=k,
        )

        filtered = []

        for doc, score in results:

            similarity = round((1 / (1 + score)) * 100)
            print(doc.metadata["topic"], similarity)
            # minimum similarity

            doc.metadata["similarity"] = similarity

            filtered.append(doc)

        return filtered