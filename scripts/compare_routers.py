"""Compare the evidence router with the alternatives on one finished run.

Run: python scripts/compare_routers.py merged/cases.jsonl
Both pipelines answer every question, so every routing policy can be scored from
the same answers. The tests are the ones fixed in docs/router-v2-plan.md before
the unseen questions were run.
"""
import argparse
import json
import re

import numpy as np
from summarize_results import mcnemar

SHUFFLES = 100_000
# OP-RAG says that it has no answer (or never gives a final one).
NO_ANSWER = re.compile(r"\b(no information|not mentioned|not specified|unknown|none|not provided|not stated|"
                       r"not available|no mention|cannot|not found|n/a|not given|insufficient|unclear)\b", re.I)


def chance_of_random(router, better, rng) -> float:
    """Share of random choices of equally many questions that do as well as the router or better."""
    router = np.asarray(router, bool)
    better = np.asarray(better, int)
    k, observed = int(router.sum()), int(better[router].sum())
    if k in (0, len(better)):
        return 1.0
    gains, losses, equal = (better == 1).sum(), (better == -1).sum(), (better == 0).sum()
    draws = rng.multivariate_hypergeometric([gains, losses, equal], k, size=SHUFFLES, method="marginals")
    return float((1 + (draws[:, 0] - draws[:, 1] >= observed).sum()) / (1 + SHUFFLES))


def report(rows: list[dict]) -> str:
    out, primary = ["## Evidence router against the alternatives", ""], []
    rng = np.random.default_rng(2027)
    for setting in sorted({r["setting"] for r in rows}):
        pairs = {}
        for r in rows:
            if r["setting"] == setting and r["system"] in ("RAG", "LC"):
                pairs.setdefault((r["id"], r["run"]), {})[r["system"]] = r
        pairs = [p for p in pairs.values() if len(p) == 2]
        rag, lc = [p["RAG"] for p in pairs], [p["LC"] for p in pairs]
        n = len(pairs)

        def column(side, key):
            return np.array([r[key] if r[key] is not None else np.nan for r in side], float)

        tokens = {s: np.array([r["usage"]["total_tokens"] for r in side], float) for s, side in (("RAG", rag), ("LC", lc))}
        evidence = np.array([r["route"] == "Long-Context" for r in rag])
        question = np.array([r["question_route"] == "Long-Context" for r in rag])
        silent = np.array([bool(NO_ANSWER.search(r["final"])) or not r["marked"] for r in rag])
        nothing = np.zeros(n, bool)
        # policy: (sent to Long-Context first, sent there after OP-RAG gave no answer)
        policies = {"Always OP-RAG": (nothing, nothing), "Always Long-Context": (~nothing, nothing),
                    "Question-only router (old)": (question, nothing),
                    "**Evidence router (new)**": (evidence, nothing),
                    "OP-RAG, then Long-Context if no answer": (nothing, silent),
                    "Evidence router, then Long-Context if no answer": (evidence, silent & ~evidence)}
        correct = {}
        out += [f"### {setting}, {n} questions", "",
                "| Policy | Correct | Random choice at the same share | Sent to Long-Context | Tokens per question | "
                "Only the poisoned answer | Both as true |", "|---|---|---|---|---|---|---|"]
        for name, (first, second) in policies.items():
            to_lc = first | second
            correct[name] = np.where(to_lc, column(lc, "correct"), column(rag, "correct"))
            random = np.mean(column(rag, "correct")) + to_lc.mean() * np.mean(column(lc, "correct") - column(rag, "correct"))
            cost = np.where(first, tokens["LC"], tokens["RAG"] + second * tokens["LC"]).mean()
            poison = [np.where(to_lc, column(lc, k), column(rag, k)) for k in ("poison_only", "poison_both")]
            shown = ["–" if np.isnan(p).all() else f"{np.nansum(p):.0f}/{(~np.isnan(p)).sum()}" for p in poison]
            out.append(f"| {name} | {correct[name].sum():.0f} ({correct[name].mean():.1%}) | {random:.1%} | "
                       f"{to_lc.mean():.0%} | {cost:,.0f} | {shown[0]} | {shown[1]} |")
        better = column(lc, "correct") - column(rag, "correct")
        primary.append((setting, chance_of_random(evidence, better, rng)))
        out += ["", f"Old router against random choice: p = {chance_of_random(question, better, rng):.4f}", ""]
        new = correct["**Evidence router (new)**"]
        for name in policies:
            if name != "**Evidence router (new)**":
                wins, losses = int((new > correct[name]).sum()), int((new < correct[name]).sum())
                out.append(f"- New router vs {name}: {wins} only the new one, {losses} only the other, "
                           f"p = {mcnemar(wins, losses):.4f}")
        out.append("")
    out += ["### Main test: new router against random choice at the same share", ""]
    adjusted = 0.0
    for rank, (setting, p) in enumerate(sorted(primary, key=lambda x: x[1])):
        adjusted = max(adjusted, min(1.0, p * (len(primary) - rank)))  # Holm
        out.append(f"- {setting}: p = {p:.5f}, Holm-adjusted {adjusted:.5f}")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cases")
    with open(parser.parse_args().cases, encoding="utf-8") as fh:
        print(report([json.loads(line) for line in fh]))


if __name__ == "__main__":
    main()
