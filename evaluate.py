"""Evaluate OP-RAG, Long-Context and the Hybrid (fuzzy-routed) system.

Usage
-----
    python evaluate.py                    # full run (needs GROQ_API_KEY)
    python evaluate.py --runs 5           # repeat each query 5 times
    python evaluate.py --routing-only     # router accuracy only, no API key needed

For every test case the script records:
* the router's decision and whether it matches the expected route
  (complexity "low" -> OP-RAG, "high" -> Long-Context);
* answers, KPR, TTFT and end-to-end latency for OP-RAG and Long-Context;
* the Hybrid result, i.e. the pipeline the router picked for that query.

Results are printed and saved as JSON under ``results/`` so tables and plots
in the paper can be rebuilt from the raw numbers.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone

from src.evaluation.metrics import calculate_kpr

EXPECTED_ROUTE = {"low": "OP-RAG", "high": "Long-Context"}
PIPELINE_KEYS = {"OP-RAG": "RAG", "Long-Context": "LC"}


def load_dataset(filepath: str):
    with open(filepath, "r", encoding="utf-8") as file:
        return json.load(file)


def _parse_float_env(name: str):
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        print(f"Warning: ignoring invalid value for {name}: {value!r}")
        return None


def _empty_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _accumulate_usage(total_usage: dict[str, int], usage_info: dict[str, int]):
    for key in total_usage:
        total_usage[key] += int(usage_info.get(key, 0) or 0)


def _estimate_cost(usage_info, input_cost_per_million, output_cost_per_million):
    if input_cost_per_million is None or output_cost_per_million is None:
        return None
    prompt_cost = (usage_info["prompt_tokens"] / 1_000_000) * input_cost_per_million
    completion_cost = (usage_info["completion_tokens"] / 1_000_000) * output_cost_per_million
    return prompt_cost + completion_cost


def _mean_sd(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, sd


def evaluate_routing(test_cases, analyzer, router) -> list[dict]:
    """Route every query and compare with the expected route from its label."""
    rows = []
    for test in test_cases:
        start = time.perf_counter()
        sd = analyzer.calculate_semantic_density(test["query"])
        mhr = analyzer.calculate_multihop_requirement(test["query"])
        result = router.decide_route(sd, mhr)
        routing_time = time.perf_counter() - start
        expected = EXPECTED_ROUTE.get(str(test.get("complexity", "")).lower())
        rows.append({
            "query": test["query"],
            "complexity": test.get("complexity"),
            "semantic_density": sd,
            "multihop_req": mhr,
            "fuzzy_score": float(result["score"]),
            "decision": result["decision"],
            "expected": expected,
            "correct": expected is not None and result["decision"] == expected,
            "routing_time": routing_time,
        })
    return rows


def summarize_routing(rows: list[dict]) -> dict:
    routes = ["OP-RAG", "Long-Context"]
    labelled = [r for r in rows if r["expected"] in routes]
    correct = sum(r["correct"] for r in labelled)
    confusion = {exp: {pred: 0 for pred in routes} for exp in routes}
    for r in labelled:
        if r["decision"] in routes:
            confusion[r["expected"]][r["decision"]] += 1
    accuracy = correct / len(labelled) if labelled else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": len(labelled), "confusion": confusion}


def print_routing_report(rows: list[dict], summary: dict):
    print("\n🧭 ROUTING REPORT")
    print("=" * 60)
    for r in rows:
        mark = "✓" if r["correct"] else "✗"
        print(f"{mark} SD={r['semantic_density']:.3f} MHR={r['multihop_req']:.2f} "
              f"score={r['fuzzy_score']:.1f} -> {r['decision']:<12} (expected {r['expected']}) | {r['query']}")
    c = summary["confusion"]
    print(f"\nRouting accuracy: {summary['correct']}/{summary['total']} = {summary['accuracy']:.1%}")
    print("Confusion matrix (rows = expected, columns = predicted):")
    print(f"{'':>14}{'OP-RAG':>10}{'Long-Context':>14}")
    for exp in ("OP-RAG", "Long-Context"):
        print(f"{exp:>14}{c[exp]['OP-RAG']:>10}{c[exp]['Long-Context']:>14}")


def _timed_generate(pipeline, query: str, **kwargs):
    start = time.perf_counter()
    answer, ttft, usage = pipeline.generate(query, **kwargs)
    total = time.perf_counter() - start
    return answer, ttft, total, usage


def run_evaluation(dataset_path: str, runs: int, top_k: int, routing_only: bool, out_dir: str):
    from src.analyzer.query_analyzer import QueryAnalyzer
    from src.router.fuzzy_controller import FuzzyLogicController

    print("=" * 60)
    print("📊 Hybrid-RAG evaluation")
    print("=" * 60)

    dataset = load_dataset(dataset_path)
    corpus = dataset["corpus"]
    test_cases = dataset["test_cases"]

    routing_rows = evaluate_routing(test_cases, QueryAnalyzer(), FuzzyLogicController())
    routing_summary = summarize_routing(routing_rows)
    print_routing_report(routing_rows, routing_summary)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_path,
        "runs": runs,
        "top_k": top_k,
        "routing": {"summary": routing_summary, "cases": routing_rows},
    }

    if not routing_only:
        from src.pipelines.pipeline_factory import PipelineFactory

        rag = PipelineFactory.get_pipeline("OP-RAG")
        lc = PipelineFactory.get_pipeline("Long-Context")
        rag.ingest_documents(corpus)
        full_context = "\n".join(corpus)

        systems = {k: {"ttft": [], "latency": [], "kpr": [], "usage": _empty_usage()}
                   for k in ("RAG", "LC", "Hybrid")}
        case_results = []

        print(f"\n🚀 Running {len(test_cases)} test cases x {runs} run(s)...\n")
        for i, (test, route) in enumerate(zip(test_cases, routing_rows), 1):
            query, poison = test["query"], test.get("poison_terms") or []
            print(f"--- Test Case {i}: {query} ---")
            for run in range(1, runs + 1):
                outputs = {
                    "RAG": _timed_generate(rag, query, top_k=top_k),
                    "LC": _timed_generate(lc, query, context=full_context),
                }
                # The Hybrid system answers with the pipeline the router chose;
                # its latency also pays for the routing step (spaCy + fuzzy).
                answer, ttft, total, usage = outputs[PIPELINE_KEYS[route["decision"]]]
                rt = route["routing_time"]
                outputs["Hybrid"] = (answer, ttft + rt, total + rt, usage)

                kprs = {}
                for name, (answer, ttft, total, usage) in outputs.items():
                    kpr = calculate_kpr(answer, test["ground_truth"], poison)
                    kprs[name] = kpr
                    systems[name]["ttft"].append(ttft)
                    systems[name]["latency"].append(total)
                    systems[name]["kpr"].append(kpr)
                    _accumulate_usage(systems[name]["usage"], usage)
                    case_results.append({"case": i, "run": run, "system": name,
                                         "route": route["decision"], "answer": answer,
                                         "ttft": ttft, "latency": total, "kpr": kpr, "usage": usage})
                print(f"  run {run}: RAG TTFT {outputs['RAG'][1]:.3f}s KPR {kprs['RAG']}% | "
                      f"LC TTFT {outputs['LC'][1]:.3f}s KPR {kprs['LC']}% | Hybrid -> {route['decision']}")

        cost_in = _parse_float_env("GROQ_INPUT_COST_PER_1M_TOKENS")
        cost_out = _parse_float_env("GROQ_OUTPUT_COST_PER_1M_TOKENS")

        print("\n🏆 SUMMARY (mean ± SD over all cases and runs)")
        print("=" * 60)
        summary = {}
        for name, data in systems.items():
            ttft_m, ttft_sd = _mean_sd(data["ttft"])
            lat_m, lat_sd = _mean_sd(data["latency"])
            kpr_m, kpr_sd = _mean_sd(data["kpr"])
            cost = _estimate_cost(data["usage"], cost_in, cost_out)
            summary[name] = {"ttft_mean": ttft_m, "ttft_sd": ttft_sd, "latency_mean": lat_m,
                             "latency_sd": lat_sd, "kpr_mean": kpr_m, "kpr_sd": kpr_sd,
                             "usage": data["usage"], "cost": cost}
            cost_txt = f" | cost ${cost:.6f}" if cost is not None else ""
            print(f"{name:<7} TTFT {ttft_m:.3f}±{ttft_sd:.3f}s | total {lat_m:.3f}±{lat_sd:.3f}s | "
                  f"KPR {kpr_m:.1f}±{kpr_sd:.1f}% | tokens {data['usage']['total_tokens']}{cost_txt}")
        if cost_in is None or cost_out is None:
            print("Cost estimate unavailable; set GROQ_INPUT_COST_PER_1M_TOKENS and GROQ_OUTPUT_COST_PER_1M_TOKENS.")

        report["summary"] = summary
        report["cases"] = case_results

    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = os.path.join(out_dir, f"evaluation_{stamp}.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n📁 Raw results saved to {out_path}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="data/test_dataset.json")
    parser.add_argument("--runs", type=int, default=1, help="repetitions per query (use 3-5 for the paper)")
    parser.add_argument("--top-k", type=int, default=2, help="documents retrieved by OP-RAG")
    parser.add_argument("--routing-only", action="store_true", help="only measure routing accuracy (no LLM calls)")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    run_evaluation(args.dataset, max(1, args.runs), args.top_k, args.routing_only, args.out_dir)


if __name__ == "__main__":
    main()
