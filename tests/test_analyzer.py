import pytest

spacy = pytest.importorskip("spacy")
if not spacy.util.is_package("en_core_web_sm"):
    pytest.skip("spaCy model en_core_web_sm not installed", allow_module_level=True)

from src.analyzer.query_analyzer import QueryAnalyzer  # noqa: E402


@pytest.fixture(scope="module")
def analyzer():
    return QueryAnalyzer()


def test_scores_are_in_range(analyzer):
    for q in ["Hello there", "Compare SDN and NFV, and explain which one virtualizes firewalls."]:
        assert 0.0 <= analyzer.calculate_semantic_density(q) <= 1.0
        assert 0.0 <= analyzer.calculate_multihop_requirement(q) <= 1.0


def test_empty_query(analyzer):
    assert analyzer.calculate_semantic_density("   ") == 0.0
    assert analyzer.calculate_multihop_requirement("") == 0.0


def test_multihop_query_scores_higher(analyzer):
    simple = analyzer.calculate_multihop_requirement("What is the latency of OP-RAG?")
    complex_ = analyzer.calculate_multihop_requirement("Compare SDN and NFV, and state which is faster.")
    assert complex_ > simple
