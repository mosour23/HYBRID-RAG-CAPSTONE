"""How the evidence router was designed. Uses benchmark v1 only; needs no model or key.

Run: python scripts/design_evidence_router.py
Reads the saved retriever scores (``scripts/retrieval_scores.py``) and the outcome of
both pipelines on all 400 questions, and compares routers that send the same share
of questions (25%) to Long-Context, with 10-fold cross-validation by question.
"Gain" is the accuracy above random routing with the same share.
"""
import itertools
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluate import load_benchmark  # noqa: E402
from src.router.evidence_router import PARAMS, THRESHOLD, evidence_signals, fuzzy_score  # noqa: E402

BENCHMARK = ROOT / "data" / "benchmark" / "benchmark_v1.jsonl.gz"
SHARE, TOP_K = 0.25, 4
GRID = [dict(zip(("missing_link", "tail", "multihop"), values)) for values in itertools.product(
    ((0.0, 0.3), (0.1, 0.5), (0.2, 0.6), (0.3, 0.7)),
    ((0.2, 0.5), (0.3, 0.6), (0.4, 0.7), (0.25, 0.75)),
    ((0.1, 0.4), (0.2, 0.6), (0.0, 0.8)))]


def load() -> dict:
    saved = json.loads(BENCHMARK.with_name("benchmark_v1_retrieval.json").read_text())
    outcomes = json.loads((ROOT / "docs" / "results" / "benchmark_v1_outcomes.json").read_text(encoding="utf-8"))
    rows = []
    for setting in ("clean", "poisoned"):
        for case in load_benchmark(str(BENCHMARK), "all", setting):
            key = f"{setting}/{case['id']}"
            signals = evidence_signals(case["passages"], saved["scores"][key]["query"], TOP_K)
            result = outcomes[key]
            rows.append({"id": case["id"], "setting": setting, **signals, "multihop": saved["multihop"][case["id"]],
                         "rag": result["RAG"]["correct"], "lc": result["LC"]["correct"],
                         "rag_tokens": result["RAG"]["tokens"], "lc_tokens": result["LC"]["tokens"],
                         "old": result["question_route"] == "Long-Context"})
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def gain(chosen, d, rows) -> float:
    """Accuracy above random routing at the same share, averaged over both settings."""
    parts = []
    for setting in ("clean", "poisoned"):
        at = rows[d["setting"][rows] == setting]
        better = (d["lc"] - d["rag"])[at]
        parts.append((chosen[at] * better).mean() - chosen[at].mean() * better.mean())
    return float(np.mean(parts))


def cut(score, rows):
    return score > np.quantile(score[rows], 1 - SHARE)


def main():
    d = load()
    everything = np.arange(len(d["id"]))
    scores = [fuzzy_score(d["missing_link"], d["tail"], d["multihop"], p) for p in GRID]
    single = {"missing link only": d["missing_link"], "tail only": d["tail"], "multi-hop only": d["multihop"]}
    chosen = {name: [] for name in ("fuzzy, 3 signals", *single)}
    ids = np.unique(d["id"])
    for repeat in range(5):
        order = np.random.default_rng(repeat).permutation(len(ids))
        fold = order[np.searchsorted(ids, d["id"])] % 10
        picks = {name: np.zeros(len(everything)) for name in chosen}
        for k in range(10):
            train, held = everything[fold != k], everything[fold == k]
            best = max(scores, key=lambda s: gain(cut(s, train), d, train))
            picks["fuzzy, 3 signals"][held] = cut(best, train)[held]
            for name, score in single.items():
                picks[name][held] = cut(score, train)[held]
        for name in chosen:
            chosen[name].append(picks[name])
    final = fuzzy_score(d["missing_link"], d["tail"], d["multihop"]) > THRESHOLD
    chosen["question-only router (old)"] = [d["old"].astype(float)]
    chosen["final router, all v1 data (not cross-validated)"] = [final.astype(float)]
    for setting in ("clean", "poisoned"):
        at = everything[d["setting"] == setting]
        print(f"\n{setting}: always OP-RAG {d['rag'][at].mean():.1%}, always Long-Context {d['lc'][at].mean():.1%}")
        for name, runs in chosen.items():
            accuracy, share, tokens, extra = np.mean([(
                np.where(z[at] > 0, d["lc"][at], d["rag"][at]).mean(), z[at].mean(),
                np.where(z[at] > 0, d["lc_tokens"][at], d["rag_tokens"][at]).mean(),
                (z[at] * (d["lc"] - d["rag"])[at]).mean() - z[at].mean() * (d["lc"] - d["rag"])[at].mean())
                for z in runs], axis=0)
            print(f"  {name:<48} correct {accuracy:.1%} | to Long-Context {share:.0%} | "
                  f"tokens {tokens:,.0f} | gain {extra:+.1%}")
    best = max(range(len(GRID)), key=lambda i: gain(cut(scores[i], everything), d, everything))
    print(f"\nBest breakpoints on all v1 data: {GRID[best]}\nUsed by the router:              {PARAMS}")


if __name__ == "__main__":
    main()
