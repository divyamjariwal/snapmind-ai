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


def weighted_rrf(dense_ids, bm25_ids, alpha=0.5, k=60):
    """
    Weighted Reciprocal Rank Fusion over two ranked id lists.

        score(d) = 2 * ( alpha       / (k + rank_bm25(d))
                       + (1 - alpha) / (k + rank_dense(d)) )

    alpha = 0.5 gives exactly standard RRF. Returns [(doc_id, score)] sorted
    by score, highest first.
    """
    scores = {}
    for rank, doc_id in enumerate(dense_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 2 * (1 - alpha) / (k + rank)
    for rank, doc_id in enumerate(bm25_ids, start=1):
        scores[doc_id] = scores.get(doc_id, 0.0) + 2 * alpha / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class QueryAdaptiveRRF:
    """
    Query-Adaptive Reciprocal Rank Fusion (QA-RRF).

    Plain RRF trusts lexical (BM25) and dense retrieval equally for every
    query. QA-RRF sets the BM25 weight per query from how *lexically specific*
    the query is with respect to the indexed corpus:

        specificity(q) = |{t in q : 0 < df(t)/N <= tau}| / |q|
        alpha(q)       = alpha_min + (alpha_max - alpha_min) * specificity(q)

    A query made of rare words that actually occur in the corpus
    ("gate score 2024", "keyerror traceback") gets a high alpha and leans on
    BM25. A vague, descriptive query ("my exam result page") is made of
    common or unseen words, gets a low alpha and leans on dense retrieval.

    No training and no LLM call: it needs only the document frequencies the
    BM25 index already has.
    """

    def __init__(self, df, n_docs, tau=0.05, alpha_min=0.2, alpha_max=0.8, k=60):
        self.df = df
        self.n_docs = n_docs
        self.tau = tau
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.k = k

    def specificity(self, query_tokens):
        if not query_tokens:
            return 0.0
        specific = sum(
            1
            for t in query_tokens
            if 0 < self.df.get(t, 0) <= self.tau * self.n_docs
        )
        return specific / len(query_tokens)

    def alpha(self, query_tokens):
        s = self.specificity(query_tokens)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * s

    def fuse(self, dense_ids, bm25_ids, query_tokens):
        a = self.alpha(query_tokens)
        return weighted_rrf(dense_ids, bm25_ids, alpha=a, k=self.k), a
