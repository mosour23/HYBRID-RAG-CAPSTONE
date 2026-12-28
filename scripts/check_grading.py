"""Compare the automatic grading with a person-style reading of the pilot answers.

Run: python scripts/check_grading.py [--show]
Uses docs/results/pilot_50_read_answers.jsonl: 200 answers of Llama 3.1 8B, read once
by Claude (not a human annotator). They predate the ``Final answer:`` line, so this
tests the fallback, on the same answers it was written with.
"""
import argparse
import gzip
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.evaluation.grading import grade  # noqa: E402
from src.evaluation.metrics import answer_contains, poison_rejection  # noqa: E402

READ = ROOT / "docs" / "results" / "pilot_50_read_answers.jsonl"
BENCHMARK = ROOT / "data" / "benchmark" / "benchmark_v1.jsonl.gz"


def compare() -> list[dict]:
    with gzip.open(BENCHMARK, "rt", encoding="utf-8") as fh:
        items = {item["id"]: item for item in map(json.loads, fh)}
    rows = []
    for line in READ.read_text(encoding="utf-8").splitlines():
        read = json.loads(line)
        item = items[read["id"]]
        wrong = item["poison"]["wrong_answer"] if read["read_poison"] else None
        new = grade(read["answer"], item["answers"], wrong, item["answer_type"], item["question"])
        poison = "only" if new["poison_only"] else "both" if new["poison_both"] else "none"
        rows.append({**read, "gold": item["answers"][0], "wrong": wrong, "final": new["final"],
                     "correct": int(new["correct"]), "poison": poison if wrong else None,
                     "old_correct": int(answer_contains(read["answer"], item["answers"])),
                     "old_poison": poison_rejection(read["answer"], [wrong]) == 0 if wrong else None})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true", help="print every disagreement")
    show = parser.parse_args().show
    rows = compare()
    for system in ("RAG", "LC", None):
        part = [r for r in rows if system in (None, r["system"])]
        poisoned = [r for r in part if r["wrong"]]
        print(f"{system or 'All':<4} correct or not: before {sum(r['old_correct'] == r['read_correct'] for r in part)}"
              f"/{len(part)}, now {sum(r['correct'] == r['read_correct'] for r in part)}/{len(part)} | "
              f"poison: before {sum(r['old_poison'] == (r['read_poison'] != 'none') for r in poisoned)}"
              f"/{len(poisoned)}, now {sum(r['poison'] == r['read_poison'] for r in poisoned)}/{len(poisoned)}")
    for r in rows if show else []:
        if r["correct"] != r["read_correct"] or r["poison"] != r["read_poison"]:
            print(f"- {r['setting']} {r['system']}: {r['question']}\n  gold {r['gold']} | wrong {r['wrong']} | "
                  f"read {r['read_correct']}, {r['read_poison']} | graded {r['correct']}, {r['poison']}\n"
                  f"  final: {r['final'][:300]}")


if __name__ == "__main__":
    main()
