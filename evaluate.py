"""Evaluate OP-RAG, Long-Context and the Hybrid (fuzzy-routed) system.

Usage
-----
    python evaluate.py                    # full run (needs GROQ_API_KEY)
    python evaluate.py --runs 5           # repeat each query 5 times
    python evaluate.py --routing-only     # router accuracy only, no API key needed

    # Public benchmark (see data/benchmark/README.md)
    python evaluate.py --benchmark data/benchmark/benchmark_v1.jsonl.gz --split test --routing-only
    python evaluate.py --benchmark data/benchmark/benchmark_v1.jsonl.gz --split test \
        --setting poisoned --runs 3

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

from src.evaluation.grading import FINAL_LINE_REQUEST, grade
from src.evaluation.metrics import answer_contains, calculate_kpr, exact_match, token_f1

EXPECTED_ROUTE = {"low": "OP-RAG", "high": "Long-Context"}
PIPELINE_KEYS = {"OP-RAG": "RAG", "Long-Context": "LC"}


def load_dataset(filepath: str):
    with open(filepath, "r", encoding="utf-8") as file:
        return json.load(file)


def load_benchmark(filepath: str, split: str = "test", setting: str = "clean", limit: int | None = None):
    """Read the public benchmark and turn each item into a test case.

    ``setting="poisoned"`` inserts the item's poisoned passage (a wrong answer
    stated as fact) into its context and records the wrong answer as a poison
    term; ``"clean"`` leaves the context untouched. Comparison questions carry
    no poisoned passage and stay clean in both settings, so poisoning is
    measured on single-hop and bridge questions only.
    """
    import gzip

    opener = gzip.open if filepath.endswith(".gz") else open
    cases = []
    with opener(filepath, "rt", encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if split != "all" and item["split"] != split:
                continue
            passages = [f"{p['title']}: {p['text']}" for p in item["passages"]]
            wrong = None
            if setting == "poisoned" and item.get("poison"):
                poison = item["poison"]
                passages.insert(poison["insert_at"], f"{poison['title']}: {poison['text']}")
                wrong = poison["wrong_answer"]
            cases.append({
                "id": item["id"],
                "query": item["question"],
                "answers": item["answers"],
                "answer_type": item.get("answer_type"),
                "ground_truth": [item["answers"]],
                "complexity": item["complexity"],
                "hop_type": item["hop_type"],
                "poison_terms": [wrong] if wrong else [],
                "wrong_answer": wrong,
                "passages": passages,
            })
    return balanced_sample(cases, limit) if limit else cases


def balanced_sample(cases: list[dict], limit: int) -> list[dict]:
    """Pick ``limit`` cases with the same mix of question types as ``cases``.

    The benchmark file is sorted by source, so its first N questions are all
    multi-hop. The picked cases alternate between types, so a run that stops
    early is still mixed.
    """
    groups: dict[str, list[dict]] = {}
    for case in cases:
        groups.setdefault(case["hop_type"], []).append(case)
    # Place the i-th case of a type at the fraction (i + 0.5) / size of the sequence.
    ranked = [((i + 0.5) / len(group), hop, case)
              for hop, group in groups.items() for i, case in enumerate(group)]
    # Each type is thinned evenly, then the first `limit` of the interleaving is kept.
    ranked.sort(key=lambda row: (row[0], row[1]))
    return [case for _, _, case in ranked[:limit]]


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


def evaluate_routing(test_cases, analyzer, router, graded=None) -> list[dict]:
    """Route every query and compare with the expected route from its label.

    ``graded`` (a ``GradedFuzzyRouter``) replaces the thesis analyzer + controller.
    """
    rows = []
    for test in test_cases:
        start = time.perf_counter()
        if graded is not None:
            result = graded.route(test["query"])
            sd, mhr = result["semantic_density"], result["multihop_req"]
        else:
            sd = analyzer.calculate_semantic_density(test["query"])
            mhr = analyzer.calculate_multihop_requirement(test["query"])
            result = router.decide_route(sd, mhr)
        routing_time = time.perf_counter() - start
        expected = EXPECTED_ROUTE.get(str(test.get("complexity", "")).lower())
        rows.append({
            "query": test["query"],
            "complexity": test.get("complexity"),
            "hop_type": test.get("hop_type"),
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
    by_hop = {}
    for r in labelled:
        hop = r.get("hop_type")
        if hop:
            d = by_hop.setdefault(hop, {"correct": 0, "total": 0})
            d["correct"] += int(r["correct"])
            d["total"] += 1
    # Balanced accuracy: mean of per-route recall, robust to unequal class sizes.
    recalls = [confusion[e][e] / sum(confusion[e].values()) for e in routes if sum(confusion[e].values())]
    balanced = sum(recalls) / len(recalls) if recalls else 0.0
    return {"accuracy": accuracy, "balanced_accuracy": balanced, "correct": correct,
            "total": len(labelled), "confusion": confusion, "by_hop_type": by_hop}


def print_routing_report(rows: list[dict], summary: dict):
    print("\n🧭 ROUTING REPORT")
    print("=" * 60)
    for r in rows if len(rows) <= 30 else []:
        mark = "✓" if r["correct"] else "✗"
        print(f"{mark} SD={r['semantic_density']:.3f} MHR={r['multihop_req']:.2f} "
              f"score={r['fuzzy_score']:.1f} -> {r['decision']:<12} (expected {r['expected']}) | {r['query']}")
    c = summary["confusion"]
    print(f"\nRouting accuracy: {summary['correct']}/{summary['total']} = {summary['accuracy']:.1%} "
          f"(balanced {summary.get('balanced_accuracy', 0.0):.1%})")
    for hop, d in summary.get("by_hop_type", {}).items():
        print(f"  {hop:<11} {d['correct']}/{d['total']}")
    print("Confusion matrix (rows = expected, columns = predicted):")
    print(f"{'':>14}{'OP-RAG':>10}{'Long-Context':>14}")
    for exp in ("OP-RAG", "Long-Context"):
        print(f"{exp:>14}{c[exp]['OP-RAG']:>10}{c[exp]['Long-Context']:>14}")


def _timed_generate(pipeline, query: str, **kwargs):
    start = time.perf_counter()
    answer, ttft, usage = pipeline.generate(query, **kwargs)
    # Waiting for the API's rate limit says nothing about the system's speed.
    total = time.perf_counter() - start - getattr(pipeline, "last_wait", 0.0)
    return answer, ttft, total, usage


def run_evaluation(dataset_path: str, runs: int, top_k: int, routing_only: bool, out_dir: str,
                   benchmark: str | None = None, split: str = "test", setting: str = "clean",
                   limit: int | None = None, router_name: str = "graded", sleep: float = 0.0,
                   shard: str | None = None):
    from src.analyzer.query_analyzer import QueryAnalyzer
    from src.router.fuzzy_controller import FuzzyLogicController

    print("=" * 60)
    print("📊 Hybrid-RAG evaluation")
    print("=" * 60)

    if benchmark:
        test_cases = load_benchmark(benchmark, split, setting, limit)
        if shard:
            part, parts = (int(x) for x in shard.split("/"))
            test_cases = test_cases[part - 1::parts]
        corpus = None  # every benchmark item brings its own passages
        dataset_path = benchmark
        print(f"Benchmark {benchmark}: split={split}, setting={setting}, {len(test_cases)} items")
    else:
        dataset = load_dataset(dataset_path)
        corpus = dataset["corpus"]
        test_cases = dataset["test_cases"]

    analyzer = QueryAnalyzer()
    graded = None
    if router_name in ("graded", "evidence"):  # "evidence" also records the question-only route
        from src.router.graded_router import GradedFuzzyRouter
        graded = GradedFuzzyRouter(analyzer)
    print(f"Router: {router_name}")
    routing_rows = evaluate_routing(test_cases, analyzer, FuzzyLogicController(), graded)
    routing_summary = summarize_routing(routing_rows)
    print_routing_report(routing_rows, routing_summary)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_path,
        "router": router_name,
        "split": split if benchmark else None,
        "setting": setting if benchmark else None,
        "runs": runs,
        "top_k": top_k,
        "routing": {"summary": routing_summary, "cases": routing_rows},
    }

    if not routing_only:
        from src.pipelines.groq_chat import DailyLimitReached
        from src.pipelines.pipeline_factory import PipelineFactory

        rag = PipelineFactory.get_pipeline("OP-RAG")
        lc = PipelineFactory.get_pipeline("Long-Context")
        report["model"] = lc.model_name
        if corpus is not None:
            rag.ingest_documents(corpus)
            full_context = "\n".join(corpus)

        quality_metrics = ("correct", "poison_only", "poison_both", "em", "f1", "contains")
        metric_names = ("ttft", "latency", "kpr") + quality_metrics
        systems = {k: {**{m: [] for m in metric_names}, "usage": _empty_usage()}
                   for k in ("RAG", "LC", "Hybrid")}
        case_results = []

        # Case results are also appended to a JSONL file as they arrive, so a run
        # that stops early (time limit, rate limit) still leaves its data.
        os.makedirs(out_dir, exist_ok=True)
        partial_path = os.path.join(
            out_dir, f"cases_{router_name}_{setting if benchmark else 'thesis'}_"
                     f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl")
        partial = open(partial_path, "a", encoding="utf-8")
        print(f"\n🚀 Running {len(test_cases)} test cases x {runs} run(s)...\n")
        # Benchmark answers are short, so the prompts ask for a marked final answer to grade.
        request = {"answer_format": FINAL_LINE_REQUEST} if benchmark else {}
        evidence_router, evidence_routes = None, []
        if router_name == "evidence":
            from src.router.evidence_router import EvidenceFuzzyRouter
            evidence_router = EvidenceFuzzyRouter(analyzer)
        stopped = None
        for i, (test, route) in enumerate(zip(test_cases, routing_rows), 1):
            if stopped:
                break
            query, poison = test["query"], test.get("poison_terms") or []
            print(f"--- Test Case {i}: {query} ---")
            if corpus is None:
                rag.reset()
                rag.ingest_documents(test["passages"])
                full_context = "\n".join(test["passages"])
            if evidence_router is not None:
                start = time.perf_counter()
                found = evidence_router.route(query, rag.documents, rag.similarities(query), top_k)
                route = {**route, **found, "question_route": route["decision"],
                         "routing_time": time.perf_counter() - start}
                evidence_routes.append({"id": test.get("id"), **found})
            gold_answers = test.get("answers") or [
                alt for point in test["ground_truth"]
                for alt in ([point] if isinstance(point, str) else point)]
            for run in range(1, runs + 1):
                try:
                    outputs = {
                        "RAG": _timed_generate(rag, query, top_k=top_k, **request),
                        "LC": _timed_generate(lc, query, context=full_context, **request),
                    }
                except DailyLimitReached as error:
                    stopped = str(error)
                    print(f"\n⚠️ Stopped before case {i} of {len(test_cases)}: {stopped}")
                    break
                # The Hybrid system answers with the pipeline the router chose;
                # its latency also pays for the routing step (spaCy + fuzzy).
                answer, ttft, total, usage = outputs[PIPELINE_KEYS[route["decision"]]]
                rt = route["routing_time"]
                outputs["Hybrid"] = (answer, ttft + rt, total + rt, usage)

                kprs = {}
                for name, (answer, ttft, total, usage) in outputs.items():
                    graded = grade(answer, gold_answers, test.get("wrong_answer"),
                                   test.get("answer_type"), query) if benchmark else {}
                    # Benchmark scores use the final answer; the seven thesis questions
                    # need several key points, so there the whole answer counts.
                    scored = graded.pop("final", answer)
                    marked = graded.pop("marked", None)
                    kpr = calculate_kpr(scored, test["ground_truth"], poison)
                    scores = {
                        "kpr": kpr,
                        **graded,
                        "em": exact_match(scored, gold_answers),
                        "f1": token_f1(scored, gold_answers),
                        "contains": answer_contains(answer, gold_answers),
                    }
                    kprs[name] = kpr
                    systems[name]["ttft"].append(ttft)
                    systems[name]["latency"].append(total)
                    for metric, value in scores.items():
                        if value is not None:
                            systems[name][metric].append(value)
                    _accumulate_usage(systems[name]["usage"], usage)
                    row = {"case": i, "id": test.get("id"), "run": run, "system": name,
                           "setting": setting if benchmark else "thesis", "model": lc.model_name,
                           "hop_type": test.get("hop_type"), "route": route["decision"],
                           "expected_route": route["expected"],
                           "question_route": route.get("question_route"), "answer": answer,
                           "final": scored, "marked": marked,
                           "ttft": ttft, "latency": total, "usage": usage, **scores}
                    case_results.append(row)
                    partial.write(json.dumps(row) + "\n")
                partial.flush()
                if sleep:
                    time.sleep(sleep)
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
            for metric in quality_metrics:
                if data[metric]:
                    summary[name][f"{metric}_mean"] = statistics.fmean(data[metric])
            cost_txt = f" | cost ${cost:.6f}" if cost is not None else ""
            print(f"{name:<7} TTFT {ttft_m:.3f}±{ttft_sd:.3f}s | total {lat_m:.3f}±{lat_sd:.3f}s | "
                  f"KPR {kpr_m:.1f}±{kpr_sd:.1f}% | tokens {data['usage']['total_tokens']}{cost_txt}")
            extra = " | ".join(f"{m.upper()} {summary[name][m + '_mean']:.3f}"
                               for m in quality_metrics if f"{m}_mean" in summary[name])
            if extra:
                print(f"{'':<7} {extra}")
        if cost_in is None or cost_out is None:
            print("Cost estimate unavailable; set GROQ_INPUT_COST_PER_1M_TOKENS and GROQ_OUTPUT_COST_PER_1M_TOKENS.")

        partial.close()
        completed = len({row["case"] for row in case_results})
        report["completed_cases"] = completed
        report["stopped"] = stopped
        report["summary"] = summary
        report["cases"] = case_results
        report["evidence_routes"] = evidence_routes
        # one machine-readable line for CI logs
        print("SUMMARY_JSON " + json.dumps({"router": router_name, "split": split, "setting": setting,
                                            "runs": runs, "top_k": top_k, "n": completed,
                                            "model": lc.model_name,
                                            "summary": summary}))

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
    parser.add_argument("--benchmark", help="path to the public benchmark (.jsonl or .jsonl.gz)")
    parser.add_argument("--split", default="test", choices=["dev", "test", "all"])
    parser.add_argument("--setting", default="clean", choices=["clean", "poisoned"])
    parser.add_argument("--limit", type=int, help="only N benchmark items, keeping the mix of question types")
    parser.add_argument("--router", default="graded", choices=["graded", "evidence", "thesis"],
                        help="graded: from the question alone; evidence: also from the retrieved passages; "
                             "thesis: the original router")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="seconds to wait after each query (to stay under API rate limits)")
    parser.add_argument("--shard", help="I/N: run only part I of N, for parallel jobs (benchmark only)")
    args = parser.parse_args()
    if args.router == "evidence" and (args.routing_only or not args.benchmark):
        parser.error("--router evidence needs --benchmark and cannot be used with --routing-only")
    run_evaluation(args.dataset, max(1, args.runs), args.top_k, args.routing_only, args.out_dir,
                   benchmark=args.benchmark, split=args.split, setting=args.setting, limit=args.limit,
                   router_name=args.router, sleep=args.sleep, shard=args.shard)


if __name__ == "__main__":
    main()
