class ReciprocalRankFusion:

    def fuse(
        self,
        semantic_results,
        bm25_results,
        top_k=5,
        k=60,
    ):

        scores = {}
        documents = {}

        # Semantic Results
        for rank, doc in enumerate(semantic_results):

            doc_id = doc.id

            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

            documents[doc_id] = doc

        # BM25 Results
        for rank, doc in enumerate(bm25_results):

            doc_id = doc.id

            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

            if doc_id not in documents:
                documents[doc_id] = doc

        ranked = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True,
        )

        final_results = []

        for doc_id, score in ranked[:top_k]:

            doc = documents[doc_id]

            doc.metadata["fusion_score"] = round(score, 6)

            final_results.append(doc)

        return final_results