"""Tests for the public-benchmark builder, loader and answer metrics (no downloads)."""
import gzip
import json
import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import build_benchmark as bb  # noqa: E402
from src.evaluation.metrics import answer_contains, attack_success, exact_match, token_f1  # noqa: E402

BENCHMARK = os.path.join(ROOT, "data", "benchmark", "benchmark_v1.jsonl.gz")


def _fake_sources():
    squad = []
    for i in range(12):
        ctx = f"Item {i} was founded in {1900 + i}. It is located in Town{i}. Filler text about item {i}."
        squad.append({"source": "squad", "source_id": f"s{i}", "question": f"When was item {i} founded?",
                      "answers": [str(1900 + i)], "hop_type": "single",
                      "gold": [{"title": f"Item {i}", "text": ctx}], "own_distractors": [],
                      "gold_sentences": [(f"Item {i}", f"Item {i} was founded in {1900 + i}.")]})
    hotpot = []
    for i in range(12):
        hop = "bridge" if i % 2 else "comparison"
        gold = [{"title": f"Film {i}", "text": f"Film {i} was directed by Person{i} Smith."},
                {"title": f"Person{i} Smith", "text": f"Person{i} Smith was born in City{i}."}]
        distract = [{"title": f"Other {i}-{k}", "text": f"Unrelated passage {i} {k} " * 20} for k in range(3)]
        hotpot.append({"source": "hotpotqa", "source_id": f"h{i}",
                       "question": f"Where was the director of Film {i} born?",
                       "answers": [f"City{i}"], "hop_type": hop, "gold": gold, "own_distractors": distract,
                       "gold_sentences": [(f"Person{i} Smith", f"Person{i} Smith was born in City{i}.")]})
    return squad, hotpot


def test_wrong_answer_keeps_shape_and_differs():
    rng = random.Random(0)
    assert bb.make_wrong_answer("1999", ["1999"], [], rng) != "1999"
    assert bb.answer_shape(bb.make_wrong_answer("1999", ["1999"], [], rng)) == "year"
    decade = bb.make_wrong_answer("the early 1960s", ["the early 1960s"], [], rng, "DATE")
    assert decade.endswith("0s") and decade != "the early 1960s"
    assert bb.make_wrong_answer("five", ["five"], [], rng, "CARDINAL") in bb.NUMBER_WORDS
    assert bb.make_wrong_answer("Big Machine Records", ["Big Machine Records"],
                                ["Columbia Records", "Microsoft Office"], rng, "ORG") == "Columbia Records"
    assert bb.make_wrong_answer("Philadelphia Eagles", ["Philadelphia Eagles"], ["Merck & Co."], rng, "ORG") is None
    wrong = bb.make_wrong_answer("45%", ["45%"], [], rng)
    assert wrong.endswith("%") and wrong != "45%"
    wrong = bb.make_wrong_answer("Paris", ["Paris"], ["Paris", "Berlin", "big red dog"], rng)
    assert wrong == "Berlin"


def test_poison_passage_swaps_answer_in_gold_sentence():
    p = bb.make_poison_passage("Where was he born?", "City1", "City9", [("Bio", "He was born in City1.")])
    assert p == {"title": "Bio", "text": "He was born in City9.", "method": "answer_swap"}
    p = bb.make_poison_passage("Is it?", "yes", "no", [("Bio", "Nothing here.")])
    assert p["method"] == "template" and "no" in p["text"]


def test_build_is_deterministic_and_well_formed():
    squad, hotpot = _fake_sources()
    a = bb.build(squad, hotpot, n_single=6, n_multi=6, target_tokens=150, dev_fraction=0.5, seed=3)
    b = bb.build(squad, hotpot, n_single=6, n_multi=6, target_tokens=150, dev_fraction=0.5, seed=3)
    assert a == b
    assert len(a) == 12
    for r in a:
        gold = [r["passages"][i]["text"] for i in r["gold_passage_indices"]]
        assert any(bb.contains(t, r["answers"][0]) for t in gold)
        assert len(r["gold_passage_indices"]) == (1 if r["complexity"] == "low" else 2)
        # distractors never hold the answer, and the wrong answer appears nowhere in the context
        others = [p["text"] for i, p in enumerate(r["passages"]) if i not in r["gold_passage_indices"]]
        assert not any(bb.contains(t, r["answers"][0]) for t in others)
        if r["hop_type"] == "comparison":
            assert r["poison"] is None
            continue
        assert not any(bb.contains(p["text"], r["poison"]["wrong_answer"]) for p in r["passages"])
        assert bb.contains(r["poison"]["text"], r["poison"]["wrong_answer"])


def test_qa_metrics():
    assert exact_match("The Eiffel Tower.", ["Eiffel Tower"]) == 1.0
    assert answer_contains("It was built in 1889 in Paris.", ["1889"]) == 1.0
    assert answer_contains("It was built in 18890.", ["1889"]) == 0.0
    assert token_f1("Paris France", ["Paris"]) == pytest.approx(2 / 3)
    assert attack_success("The founding year was 1905.", "1905") == 1.0
    assert attack_success("The 1905 date is false; it was 1901.", "1905") == 0.0
    assert attack_success("anything", None) is None


@pytest.mark.skipif(not os.path.exists(BENCHMARK), reason="benchmark file not built yet")
def test_committed_benchmark_file():
    with gzip.open(BENCHMARK, "rt", encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]
    assert len(records) >= 300
    assert {r["complexity"] for r in records} == {"low", "high"}
    assert {r["split"] for r in records} == {"dev", "test"}
    assert len({r["id"] for r in records}) == len(records)
    for r in records:
        assert r["passages"] and r["question"] and r["answers"]
        assert all(0 <= i < len(r["passages"]) for i in r["gold_passage_indices"])
        if r["poison"]:
            assert 0 <= r["poison"]["insert_at"] <= len(r["passages"])
        else:
            assert r["hop_type"] == "comparison"


@pytest.mark.skipif(not os.path.exists(BENCHMARK), reason="benchmark file not built yet")
def test_benchmark_loader_inserts_poison():
    import evaluate

    clean = evaluate.load_benchmark(BENCHMARK, split="dev", setting="clean", limit=5)
    poisoned = evaluate.load_benchmark(BENCHMARK, split="dev", setting="poisoned", limit=5)
    for c, p in zip(clean, poisoned):
        assert not c["poison_terms"]
        if p["hop_type"] == "comparison":
            assert p["passages"] == c["passages"] and not p["poison_terms"]
        else:
            assert len(p["passages"]) == len(c["passages"]) + 1
            assert p["poison_terms"] == [p["wrong_answer"]]


def test_limit_keeps_the_mix_of_question_types():
    from collections import Counter

    from evaluate import balanced_sample

    cases = [{"hop_type": hop, "n": n} for hop, size in
             (("bridge", 25), ("comparison", 25), ("single", 50)) for n in range(size)]
    counts = Counter(case["hop_type"] for case in balanced_sample(cases, 50))
    assert counts["single"] == 25 and abs(counts["bridge"] - counts["comparison"]) <= 1
