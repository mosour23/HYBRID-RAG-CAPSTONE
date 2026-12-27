"""Graded router: NumPy Mamdani must match scikit-fuzzy; graded features behave sensibly."""
import numpy as np
import pytest

from src.router.graded_router import DEFAULT_PARAMS, mamdani_scores


def _skfuzzy_scores(params, points):
    fuzz = pytest.importorskip("skfuzzy")
    from skfuzzy import control as ctrl

    sd = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "sd")
    mh = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "mh")
    out = ctrl.Consequent(np.arange(0, 101, 1), "out")
    for var, (c1, c2, c3) in ((sd, params["sd"]), (mh, params["mhr"])):
        var["low"] = fuzz.trimf(var.universe, [0, 0, c2])
        var["moderate"] = fuzz.trimf(var.universe, [c1, c2, c3])
        var["high"] = fuzz.trimf(var.universe, [c2, 1, 1])
    out["RAG"] = fuzz.trimf(out.universe, [0, 0, 60])
    out["LC"] = fuzz.trimf(out.universe, [40, 100, 100])
    rules = [
        ctrl.Rule(sd["low"] & mh["low"], out["RAG"]),
        ctrl.Rule(sd["moderate"] & mh["low"], out["RAG"]),
        ctrl.Rule(sd["low"] & mh["moderate"], out["RAG"]),
        ctrl.Rule(sd["high"] | mh["high"], out["LC"]),
        ctrl.Rule(sd["moderate"] & mh["moderate"], out["LC"]),
    ]
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))
    scores = []
    for s, m in points:
        sim.input["sd"], sim.input["mh"] = s, m
        sim.compute()
        scores.append(sim.output["out"])
    return np.array(scores)


@pytest.mark.parametrize("params", [DEFAULT_PARAMS, {"sd": [0.05, 0.35, 0.8], "mhr": [0.2, 0.5, 0.95]}])
def test_numpy_mamdani_matches_skfuzzy(params):
    points = [(s, m) for s in np.linspace(0, 1, 7) for m in np.linspace(0, 1, 7)]
    ours = mamdani_scores([p[0] for p in points], [p[1] for p in points], params)
    ref = _skfuzzy_scores(params, points)
    assert np.max(np.abs(ours - ref)) < 1.5


def test_graded_multihop_is_continuous_and_monotone():
    pytest.importorskip("spacy")
    from src.analyzer.query_analyzer import QueryAnalyzer

    qa = QueryAnalyzer.__new__(QueryAnalyzer)  # graded_multihop needs no spaCy model
    base = {"comparison": 0, "choice": 0, "coordination": 0, "clause": 0, "prep_depth": 1,
            "possessive": 0, "relation": 0, "n_entities": 1}
    assert qa.graded_multihop(base) == 0.0
    more = dict(base, clause=1)
    most = dict(base, clause=1, comparison=1)
    s1, s2 = qa.graded_multihop(more), qa.graded_multihop(most)
    assert 0.0 < s1 < s2 < 1.0


def test_graded_features_on_real_questions():
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("spaCy model not installed")
    from src.analyzer.query_analyzer import QueryAnalyzer

    a = QueryAnalyzer()
    simple = a.calculate_graded_multihop("When was the Sierra Sky Park Airport formed?")
    bridge = a.calculate_graded_multihop(
        "Where was the director of the film that won the 1995 Palme d'Or born?")
    choice = a.calculate_graded_multihop("Who was born first, Andy Warhol or Alexander Butler?")
    assert bridge > simple and choice > simple
