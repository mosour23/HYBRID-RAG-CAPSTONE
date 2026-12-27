"""The pipelines must return (answer, ttft, usage) even without an API key."""
import pytest


def test_long_context_returns_three_values_without_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from src.pipelines import lc_pipeline
    monkeypatch.setattr(lc_pipeline, "load_dotenv", lambda *a, **k: None)
    pipe = lc_pipeline.LongContextPipeline()
    answer, ttft, usage = pipe.generate("q", context="c")
    assert answer.startswith("Error") and ttft == 0.0
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens"}


def test_rag_returns_three_values_without_key(monkeypatch):
    pytest.importorskip("faiss")
    pytest.importorskip("sentence_transformers")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    from src.pipelines import rag_pipeline
    monkeypatch.setattr(rag_pipeline, "load_dotenv", lambda *a, **k: None)
    pipe = rag_pipeline.RAGPipeline()
    answer, ttft, usage = pipe.generate("q", context="ignored", top_k=1)
    assert answer.startswith("Error") and ttft == 0.0
    assert set(usage) == {"prompt_tokens", "completion_tokens", "total_tokens"}


def test_evaluation_routing_summary():
    import evaluate

    rows = [
        {"expected": "OP-RAG", "decision": "OP-RAG", "correct": True},
        {"expected": "Long-Context", "decision": "OP-RAG", "correct": False},
        {"expected": "Long-Context", "decision": "Long-Context", "correct": True},
    ]
    summary = evaluate.summarize_routing(rows)
    assert summary["correct"] == 2 and summary["total"] == 3
    assert summary["confusion"]["Long-Context"]["OP-RAG"] == 1
