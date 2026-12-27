"""Compare routers on the public benchmark (no API key needed).

Routers
-------
* always-OP-RAG / always-Long-Context        trivial baselines (balanced accuracy 50%)
* thesis-fuzzy        thesis analyzer (keyword multi-hop score) + thesis controller
* length-threshold    one threshold on question length, tuned on dev
* graded-threshold    one threshold on the graded multi-hop score, tuned on dev
* graded-fuzzy-default  graded score + Mamdani controller, untuned breakpoints
* graded-fuzzy        graded score + Mamdani controller, breakpoints tuned on dev
* logistic-regression same features as the graded score plus length, trained on dev
* logreg-no-length    the same without question length

Tuning uses the dev split only. By default only dev results are printed;
``--final`` also reports the test split, which should be run once, after
every design choice is fixed.

    python scripts/router_experiments.py              # dev only
    python scripts/router_experiments.py --final --out docs/results/router_v1.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluate import load_benchmark  # noqa: E402
from src.router.graded_router import DEFAULT_PARAMS, mamdani_scores  # noqa: E402

FEATURES = ["comparison", "choice", "coordination", "clause", "prep_depth", "possessive",
            "relation", "n_entities", "n_words", "semantic_density"]


def balanced_accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    recalls = [np.mean(y_pred[y_true == c] == c) for c in (0, 1) if np.any(y_true == c)]
    return float(np.mean(recalls))


def report(name, y, pred, hop):
    y, pred, hop = np.asarray(y), np.asarray(pred), np.asarray(hop)
    row = {"router": name, "accuracy": float(np.mean(y == pred)),
           "balanced_accuracy": balanced_accuracy(y, pred),
           "long_context_share": float(np.mean(pred == 1))}
    for h in ("single", "bridge", "comparison"):
        mask = hop == h
        row[f"acc_{h}"] = float(np.mean(y[mask] == pred[mask])) if mask.any() else None
    return row


def best_threshold(values, y):
    values = np.asarray(values, dtype=float)
    cands = np.unique(values)
    best = max(cands, key=lambda t: (balanced_accuracy(y, (values > t).astype(int)), -t))
    return float(best)


def fit_logreg(X, y, l2=1.0, steps=3000, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        w -= lr * (Z.T @ (p - y) / len(y) + l2 * w / len(y))
        b -= lr * np.mean(p - y)
    return {"mu": mu, "sd": sd, "w": w, "b": b}


def predict_logreg(m, X):
    return ((((X - m["mu"]) / m["sd"]) @ m["w"] + m["b"]) > 0).astype(int)


def tune_fuzzy(sd, mhr, y):
    grid = [0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
    triples = [list(t) for t in itertools.combinations(grid, 3)]
    best, best_key = None, None
    for c_sd in triples:
        for c_mh in triples:
            params = {"sd": c_sd, "mhr": c_mh, "threshold": 50.0}
            pred = (mamdani_scores(sd, mhr, params) > 50.0).astype(int)
            # prefer higher balanced accuracy, then breakpoints closer to the defaults
            dist = sum(abs(a - b) for a, b in zip(c_sd + c_mh, DEFAULT_PARAMS["sd"] + DEFAULT_PARAMS["mhr"]))
            key = (balanced_accuracy(y, pred), -dist)
            if best_key is None or key > best_key:
                best, best_key = params, key
    return best


def featurize(cases, analyzer):
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        f = analyzer.extract_features(c["query"])
        f["graded_mhr"] = analyzer.graded_multihop(f)
        f["feature_time"] = time.perf_counter() - t0
        f["thesis_sd"] = analyzer.calculate_semantic_density(c["query"])
        f["thesis_mhr"] = analyzer.calculate_multihop_requirement(c["query"])
        rows.append(f)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=os.path.join(ROOT, "data/benchmark/benchmark_v1.jsonl.gz"))
    ap.add_argument("--final", action="store_true", help="also evaluate the test split (run once)")
    ap.add_argument("--out", help="write all results as JSON")
    args = ap.parse_args()

    from src.analyzer.query_analyzer import QueryAnalyzer
    from src.router.fuzzy_controller import FuzzyLogicController

    analyzer, thesis_ctrl = QueryAnalyzer(), FuzzyLogicController()
    splits = ["dev", "test"] if args.final else ["dev"]
    data = {}
    for split in splits:
        cases = load_benchmark(args.benchmark, split=split)
        feats = featurize(cases, analyzer)
        data[split] = {
            "y": np.array([1 if c["complexity"] == "high" else 0 for c in cases]),
            "hop": [c["hop_type"] for c in cases],
            "feats": feats,
            "X": np.array([[f[k] for k in FEATURES] for f in feats], dtype=float),
            "queries": [c["query"] for c in cases],
        }

    dev = data["dev"]
    d_sd = np.array([f["semantic_density"] for f in dev["feats"]])
    d_mh = np.array([f["graded_mhr"] for f in dev["feats"]])
    len_t = best_threshold([f["n_words"] for f in dev["feats"]], dev["y"])
    mh_t = best_threshold(d_mh, dev["y"])
    fuzzy_params = tune_fuzzy(d_sd, d_mh, dev["y"])
    logreg = fit_logreg(dev["X"], dev["y"].astype(float))
    no_len = [i for i, k in enumerate(FEATURES) if k != "n_words"]
    logreg_nolen = fit_logreg(dev["X"][:, no_len], dev["y"].astype(float))

    results = {"tuned": {"length_threshold": len_t, "graded_mhr_threshold": mh_t,
                         "fuzzy_params": fuzzy_params,
                         "logreg_weights": dict(zip(FEATURES, logreg["w"].round(3).tolist()))},
               "splits": {}}
    for split, d in data.items():
        feats, y, hop = d["feats"], d["y"], d["hop"]
        sd = np.array([f["semantic_density"] for f in feats])
        mh = np.array([f["graded_mhr"] for f in feats])
        thesis_pred = []
        t_ctrl = []
        for f in feats:
            t0 = time.perf_counter()
            dec = thesis_ctrl.decide_route(f["thesis_sd"], f["thesis_mhr"])["decision"]
            t_ctrl.append(time.perf_counter() - t0)
            thesis_pred.append(int(dec == "Long-Context"))
        t0 = time.perf_counter()
        graded_pred = (mamdani_scores(sd, mh, fuzzy_params) > 50.0).astype(int)
        t_graded = (time.perf_counter() - t0) / len(feats)
        rows = [
            report("always-OP-RAG", y, np.zeros_like(y), hop),
            report("always-Long-Context", y, np.ones_like(y), hop),
            report("thesis-fuzzy", y, thesis_pred, hop),
            report("length-threshold", y, (np.array([f["n_words"] for f in feats]) > len_t).astype(int), hop),
            report("graded-threshold", y, (mh > mh_t).astype(int), hop),
            report("graded-fuzzy-default", y, (mamdani_scores(sd, mh, DEFAULT_PARAMS) > 50.0).astype(int), hop),
            report("graded-fuzzy", y, graded_pred, hop),
            report("logistic-regression", y, predict_logreg(logreg, d["X"]), hop),
            report("logreg-no-length", y, predict_logreg(logreg_nolen, d["X"][:, no_len]), hop),
        ]
        timing = {"feature_extraction_ms_mean": 1000 * float(np.mean([f["feature_time"] for f in feats])),
                  "thesis_controller_ms_mean": 1000 * float(np.mean(t_ctrl)),
                  "graded_controller_ms_mean": 1000 * t_graded}
        errors = [{"query": q, "hop": h, "graded_mhr": float(m), "sd": float(s)}
                  for q, h, m, s, yy, pp in zip(d["queries"], hop, mh, sd, y, graded_pred) if yy != pp]
        results["splits"][split] = {"n": int(len(y)), "routers": rows, "timing": timing,
                                    "graded_fuzzy_errors": errors[:40]}

        print(f"\n=== {split} split (n={len(y)}) ===")
        print(f"{'router':<22}{'acc':>7}{'bal':>7}{'LC%':>7}{'single':>8}{'bridge':>8}{'comp':>8}")
        for r in rows:
            print(f"{r['router']:<22}{r['accuracy']:>7.3f}{r['balanced_accuracy']:>7.3f}"
                  f"{r['long_context_share']:>7.2f}{r['acc_single']:>8.3f}{r['acc_bridge']:>8.3f}"
                  f"{r['acc_comparison']:>8.3f}")
        print("timing (ms per query):", {k: round(v, 3) for k, v in timing.items()})
        if split == "dev":
            print("\nGraded features on dev (mean by question type):")
            for h in ("single", "bridge", "comparison"):
                idx = [i for i, x in enumerate(hop) if x == h]
                means = {k: round(float(np.mean([feats[i][k] for i in idx])), 2)
                         for k in FEATURES + ["graded_mhr"]}
                print(f"  {h:<11}", means)
            print("\nDev errors of graded-fuzzy (first 25):")
            for e in errors[:25]:
                print(f"  [{e['hop']}] mhr={e['graded_mhr']:.2f} sd={e['sd']:.2f} | {e['query']}")

    print("\nTuned on dev:", json.dumps(results["tuned"]))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
            fh.write("\n")


if __name__ == "__main__":
    main()
