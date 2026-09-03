import json

from backend.evaluation.metrics import RetrievalMetrics

from backend.services.ocr_search_service import OCRSearchService
from backend.services.semantic_search_service import SemanticSearchService
from backend.services.snapmind_search_service import SearchService


class Evaluator:

    def __init__(self):

        self.methods = {
            "OCR": OCRSearchService(),
            "Semantic": SemanticSearchService(),
            "SnapMind": SearchService(),
        }

        with open(
            "evaluation_dataset.json",
            "r",
            encoding="utf-8",
        ) as f:

            self.dataset = json.load(f)

    def run(self):

        final_results = {}

        for method_name, service in self.methods.items():

            print(f"\nEvaluating {method_name}...\n")

            precision_scores = []
            recall_scores = []
            mrr_scores = []
            search_times = []

            for sample in self.dataset:

                query = sample["query"]
                relevant = sample["relevant"]

                response = service.search(
                    query=query,
                    k=5,
                )

                retrieved = [
                    result["id"]
                    for result in response["results"]
                ]

                precision_scores.append(
                    RetrievalMetrics.precision_at_k(
                        retrieved,
                        relevant,
                        5,
                    )
                )

                recall_scores.append(
                    RetrievalMetrics.recall_at_k(
                        retrieved,
                        relevant,
                        5,
                    )
                )

                mrr_scores.append(
                    RetrievalMetrics.mrr(
                        retrieved,
                        relevant,
                    )
                )

                search_times.append(
                    response["search_time"]
                )

            final_results[method_name] = {
                "Precision": sum(precision_scores) / len(precision_scores),
                "Recall": sum(recall_scores) / len(recall_scores),
                "MRR": sum(mrr_scores) / len(mrr_scores),
                "Search Time": sum(search_times) / len(search_times),
            }

        print("\n" + "=" * 70)
        print("FINAL RESULTS")
        print("=" * 70)

        for method, scores in final_results.items():

            print(f"\n{method}")

            print(
                f"Precision : {scores['Precision']:.3f}"
            )

            print(
                f"Recall    : {scores['Recall']:.3f}"
            )

            print(
                f"MRR          : {scores['MRR']:.3f}"
            )

            print(
                f"Avg Time     : {scores['Search Time']:.3f}s"
            )