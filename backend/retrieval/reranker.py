from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(self):

        self.model = CrossEncoder(
            "BAAI/bge-reranker-base"
        )

    def score(
        self,
        query: str,
        document: str,
    ):

        try:

            score = self.model.predict(
                [
                    (query, document)
                ]
            )[0]

            return float(score)

        except Exception:

            return -100