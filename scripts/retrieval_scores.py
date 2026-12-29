"""Save the retriever's similarity scores for every benchmark question.

Run: python scripts/retrieval_scores.py --benchmark data/benchmark/benchmark_v1.jsonl.gz
Writes <benchmark>_retrieval.json: for each question and setting, the cosine
similarity between the question and every passage, and between the ten passages
closest to the question. It also saves the
multi-hop score of the query analyzer. Router design can then run without the embedding model.
No LLM is called and no answer is read.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluate import load_benchmark  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--model", default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(args.model)
    cases = {s: load_benchmark(args.benchmark, "all", s) for s in ("clean", "poisoned")}
    texts = sorted({t for group in cases.values() for c in group for t in [c["query"], *c["passages"]]})
    vectors = dict(zip(texts, model.encode(texts, batch_size=128, normalize_embeddings=True)))

    from src.analyzer.query_analyzer import QueryAnalyzer
    analyzer = QueryAnalyzer()
    out = {"model": args.model, "multihop": {}, "scores": {}}
    for setting, group in cases.items():
        for case in group:
            out["multihop"][case["id"]] = round(analyzer.calculate_graded_multihop(case["query"]), 4)
            passages = np.array([vectors[p] for p in case["passages"]])
            sims = passages @ vectors[case["query"]]
            top = np.argsort(-sims)[:10]
            out["scores"][f"{setting}/{case['id']}"] = {
                "query": np.round(sims, 4).tolist(),
                "top": top.tolist(),
                "between_top": np.round(passages[top] @ passages[top].T, 4).tolist(),
            }
    path = args.benchmark.replace(".jsonl.gz", "_retrieval.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"Saved {len(out['scores'])} entries to {path}")


if __name__ == "__main__":
    main()
