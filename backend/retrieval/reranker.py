from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        max_length: int = 512,
        batch_size: int = 16,
    ):

        self.model = CrossEncoder(
            model_name,
            max_length=max_length,
        )
        self.batch_size = batch_size

    def score(
        self,
        query: str,
        document: str,
    ):

        return self.score_batch(query, [document])[0]

    def score_batch(
        self,
        query: str,
        documents: list[str],
    ) -> list[float]:
        """Scores all (query, document) pairs in one batched forward pass."""

        if not documents:
            return []

        try:

            scores = self.model.predict(
                [(query, doc) for doc in documents],
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

            return [float(s) for s in scores]

        except Exception:

            return [-100.0] * len(documents)
