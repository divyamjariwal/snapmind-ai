import csv
from pathlib import Path


class EvaluationLogger:

    def __init__(self):

        self.file = Path("evaluation.csv")

        if not self.file.exists():

            with open(self.file, "w", newline="", encoding="utf-8") as f:

                writer = csv.writer(f)

                writer.writerow([
                    "method",
                    "query",
                    "results",
                    "search_time",
                    "retrieved_ids",
                ])

    def log(
        self,
        method,
        query,
        results,
        search_time,
        retrieved_ids,
    ):

        with open(self.file, "a", newline="", encoding="utf-8") as f:

            writer = csv.writer(f)

            writer.writerow([
                method,
                query,
                results,
                search_time,
                "|".join(retrieved_ids),
            ])