class RetrievalMetrics:

    @staticmethod
    def precision_at_k(
        retrieved,
        relevant,
        k,
    ):

        retrieved = retrieved[:k]

        hits = sum(
            1
            for doc in retrieved
            if doc in relevant
        )

        return hits / k
    
    @staticmethod
    def recall_at_k(
        retrieved,
        relevant,
        k,
    ):

        retrieved = retrieved[:k]

        hits = sum(
            1
            for doc in retrieved
            if doc in relevant
        )

        return hits / len(relevant)
    
    @staticmethod
    def mrr(
        retrieved,
        relevant,
    ):

        for rank, doc in enumerate(retrieved, start=1):

            if doc in relevant:

                return 1 / rank

        return 0