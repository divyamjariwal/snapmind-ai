"""
Offline evaluation harness.

Examples
--------
    # main comparison table (test split)
    python scripts/evaluate.py --suite baselines --name baselines

    # ablations
    python scripts/evaluate.py --suite ablation-fields --name ablation_fields
    python scripts/evaluate.py --suite ablation-pipeline --name ablation_pipeline

    # tune on the dev split instead of test
    python scripts/evaluate.py --suite ablation-pipeline --split dev --name tune

    # only some systems
    python scripts/evaluate.py --suite baselines --systems "BM25 (OCR),SnapMind (QA-RRF)"

    # how much do the queries overlap with the LLM metadata?
    python scripts/evaluate.py --audit-leakage
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for `backend`

import argparse
import sys

from backend.evaluation.experiments import REFERENCE, SUITES, get_suite


def main():
    parser = argparse.ArgumentParser(description="SnapMind offline retrieval evaluation")
    parser.add_argument("--dataset", default="eval_queries_snapmind.json")
    parser.add_argument("--metadata-dir", default="data/metadata")
    parser.add_argument("--suite", default="baselines", help=f"{', '.join(SUITES)} or all")
    parser.add_argument("--systems", default=None, help="comma-separated system names to keep")
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"])
    parser.add_argument("--k", default="1,3,5,10", help="cutoffs, e.g. 1,3,5,10")
    parser.add_argument("--depth", type=int, default=100, help="results retrieved per query")
    parser.add_argument("--out", default="results")
    parser.add_argument("--name", default=None, help="output folder name (default: timestamp)")
    parser.add_argument("--audit-leakage", action="store_true",
                        help="only run the query-leakage audit and print it")
    args = parser.parse_args()

    if args.audit_leakage:
        from backend.evaluation.corpus import load_corpus
        from backend.evaluation.leakage import audit, format_audit
        from backend.evaluation.queries import load_queries
        records = load_corpus(args.metadata_dir)
        queries = load_queries(args.dataset, split=args.split)
        print(format_audit(audit(queries, records)))
        return

    configs = get_suite(args.suite)
    if args.systems:
        wanted = [s.strip() for s in args.systems.split(",")]
        configs = [c for c in configs if c.name in wanted]
        missing = set(wanted) - {c.name for c in configs}
        if missing:
            sys.exit(f"Unknown system(s) in suite '{args.suite}': {', '.join(sorted(missing))}")

    from backend.evaluation.evaluator import Evaluator
    Evaluator(
        dataset_path=args.dataset,
        metadata_dir=args.metadata_dir,
        split=args.split,
        ks=tuple(int(k) for k in args.k.split(",")),
        depth=args.depth,
        out_dir=args.out,
        name=args.name,
    ).run(configs, reference=REFERENCE)


if __name__ == "__main__":
    main()
