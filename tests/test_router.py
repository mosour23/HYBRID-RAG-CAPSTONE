import pytest

pytest.importorskip("skfuzzy")

from src.router.fuzzy_controller import FuzzyLogicController  # noqa: E402


@pytest.fixture(scope="module")
def router():
    return FuzzyLogicController()


def test_simple_query_goes_to_rag(router):
    assert router.decide_route(0.0, 0.0)["decision"] == "OP-RAG"


def test_strong_multihop_goes_to_long_context(router):
    assert router.decide_route(0.1, 1.0)["decision"] == "Long-Context"


def test_moderate_both_goes_to_long_context(router):
    assert router.decide_route(0.5, 0.5)["decision"] == "Long-Context"


def test_score_is_within_universe(router):
    for sd in (0.0, 0.25, 0.5, 0.75, 1.0):
        for mhr in (0.0, 0.5, 1.0):
            score = router.decide_route(sd, mhr)["score"]
            assert 0.0 <= score <= 100.0
