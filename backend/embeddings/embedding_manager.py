from langchain_huggingface import HuggingFaceEmbeddings


class EmbeddingManager:
    """
    Generates embeddings for text using a Hugging Face model.
    """

    def __init__(self):

        self.embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    def embed(self, text: str):

        return self.embedding_model.embed_query(text)