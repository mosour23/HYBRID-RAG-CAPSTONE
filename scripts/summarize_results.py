"""Merge the case files of one or more evaluation jobs and print the result tables.

Run: python scripts/summarize_results.py results/ --out merged/
Reads every cases_*.jsonl under the folder (standard library only). Percentages
carry 95% Wilson intervals; differences between systems are paired, with an exact
McNemar test, because every system answers the same questions.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics

SYSTEMS = {"RAG": "Always OP-RAG", "LC": "Always Long-Context", "Hybrid": "Hybrid (fuzzy router)"}


def wilson(hits: float, n: int, z: float = 1.96) -> tuple[float, float]:
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def share(rows: list[dict], metric: str) -> str:
    values = [r[metric] for r in rows if r[metric] is not None]
    if not values:
        return "–"
    low, high = wilson(sum(values), len(values))
    return f"{sum(values):.0f}/{len(values)} = {sum(values) / len(values):.0%} ({low:.0%}–{high:.0%})"


def load(folder: str) -> list[dict]:
    rows = []
    for path in sorted(pathlib.Path(folder).rglob("cases_*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return sorted(rows, key=lambda r: (r["setting"], r["id"], r["run"], r["system"]))


def report(rows: list[dict]) -> str:
    out = []
    for setting in sorted({r["setting"] for r in rows}):
        part = [r for r in rows if r["setting"] == setting]
        by_system = {s: [r for r in part if r["system"] == s] for s in SYSTEMS}
        questions = len({r["id"] for r in part})
        models = ", ".join(sorted({r["model"] for r in part}))
        out += [f"### {setting}: {questions} questions, model {models}", "",
                "| System | Correct | Gave only the poisoned answer | Gave both as true | "
                "Marked final answer | "
                "Tokens in / out per question | Mean latency |", "|---|---|---|---|---|---|---|"]
        for system, label in SYSTEMS.items():
            data = by_system[system]
            mean = lambda f: statistics.fmean(f(r) for r in data)
            out.append(f"| {label} | {share(data, 'correct')} | {share(data, 'poison_only')} | "
                       f"{share(data, 'poison_both')} | {sum(r['marked'] for r in data)}/{len(data)} | "
                       f"{mean(lambda r: r['usage']['prompt_tokens']):.0f} / "
                       f"{mean(lambda r: r['usage']['completion_tokens']):.0f} | "
                       f"{mean(lambda r: r['latency']):.1f}s |")
        out += ["", "| Question type | " + " | ".join(SYSTEMS.values()) + " | Routed as labelled |",
                "|---|---|---|---|---|"]
        for hop in sorted({r["hop_type"] for r in part}):
            cells = [share([r for r in by_system[s] if r["hop_type"] == hop], "correct") for s in SYSTEMS]
            routed = [r["route"] == r["expected_route"] for r in by_system["Hybrid"] if r["hop_type"] == hop]
            out.append(f"| {hop} | " + " | ".join(cells) + f" | {sum(routed)}/{len(routed)} |")
        out.append("")
        for a, b in (("RAG", "LC"), ("Hybrid", "RAG"), ("Hybrid", "LC")):
            for metric, name in (("correct", "correct"), ("poison_only", "only the poisoned answer")):
                other = {(r["id"], r["run"]): r[metric] for r in by_system[b]}
                pairs = [(r[metric], other[r["id"], r["run"]]) for r in by_system[a] if r[metric] is not None]
                if pairs:
                    only_a = sum(x > y for x, y in pairs)
                    only_b = sum(x < y for x, y in pairs)
                    out.append(f"- {SYSTEMS[a]} vs {SYSTEMS[b]}, {name}: {only_a} only the first, "
                               f"{only_b} only the second, p = {mcnemar(only_a, only_b):.3f}")
        out.append("")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    rows = load(args.folder)
    if not rows:
        raise SystemExit(f"No cases_*.jsonl files under {args.folder}")
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    text = report(rows)
    (out / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
