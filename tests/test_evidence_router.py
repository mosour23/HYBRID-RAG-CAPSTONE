import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from src.router.evidence_router import evidence_signals, fuzzy_score  # noqa: E402

PASSAGES = ["Red (album): Red is an album by Taylor Swift.", "Tesla: Tesla was an engineer.",
            "Taylor Swift: She was born in 1989.", "Paris: Paris is in France."]


def test_missing_link_is_a_passage_named_by_a_retrieved_one():
    signals = evidence_signals(PASSAGES, [0.8, 0.5, 0.3, 0.1], top_k=2)
    assert signals == {"missing_link": 0.3, "tail": 0.3}
    assert evidence_signals(PASSAGES, [0.8, 0.2, 0.5, 0.1], top_k=2)["missing_link"] == 0.0


def test_rules():
    link, enough, many_hops, easy = fuzzy_score([0.5, 0.0, 0.0, 0.0], [0.1, 0.1, 0.7, 0.7], [0.0, 0.9, 0.9, 0.0])
    assert link > 50 and many_hops > 50
    assert enough < 50 and easy < 50


def test_the_design_script_still_picks_the_frozen_breakpoints():
    import design_evidence_router as design

    data = design.load()
    rows = np.arange(len(data["id"]))
    best = max(design.GRID, key=lambda p: design.gain(design.cut(design.fuzzy_score(
        data["missing_link"], data["tail"], data["multihop"], p), rows), data, rows))
    assert best == design.PARAMS


def test_random_choice_test():
    from compare_routers import chance_of_random

    better = np.array([1] * 20 + [0] * 80)
    rng = np.random.default_rng(0)
    assert chance_of_random(better == 1, better, rng) < 0.001
    assert chance_of_random(np.arange(100) >= 80, better, rng) == 1.0


def test_version_2_shares_nothing_with_version_1():
    import gzip

    seen, gold = [], []
    for version in ("v1", "v2"):
        with gzip.open(ROOT / "data" / "benchmark" / f"benchmark_{version}.jsonl.gz", "rt", encoding="utf-8") as fh:
            items = [json.loads(line) for line in fh]
        seen.append({i["source_id"] for i in items} | {i["question"] for i in items})
        gold.append({i["passages"][k]["text"] for i in items for k in i["gold_passage_indices"]})
    assert not seen[0] & seen[1]
    assert not gold[0] & gold[1]
