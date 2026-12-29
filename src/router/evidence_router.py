"""Fuzzy router that looks at the evidence found, not only at the question.

The full-benchmark run of 28 December 2026 showed that Long-Context helps mainly
when the retriever missed a passage the answer needs; the type of question says
little about that. This router therefore decides after retrieval and before any
LLM call, from three signals between 0 and 1:

``missing_link``  similarity to the question of the closest passage that was not
                  retrieved although a retrieved passage mentions its title
                  (0 when there is none);
``tail``          similarity to the question of the best passage that just missed
                  the cut: when it is high, relevant text was left out;
``multihop``      the graded multi-hop score of the question.

Rules (Mamdani, centroid; "low" is the complement of "high"):

1. missing_link high                      -> Long-Context
2. tail high AND multihop high            -> Long-Context
3. missing_link low AND tail low          -> OP-RAG
4. missing_link low AND multihop low      -> OP-RAG

The breakpoints were chosen on benchmark v1 only (``scripts/design_evidence_router.py``).
"""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np

# Each signal is fully "low" at the first value and fully "high" at the second.
PARAMS = {"missing_link": (0.0, 0.3), "tail": (0.3, 0.6), "multihop": (0.2, 0.6)}
THRESHOLD = 50.0

_Z = np.arange(0.0, 101.0, 2.0)
_OUT_RAG = np.clip((60.0 - _Z) / 60.0, 0.0, 1.0)
_OUT_LC = np.clip((_Z - 40.0) / 60.0, 0.0, 1.0)


def _title(passage: str) -> str:
    """The title of a "Title: text" passage, without a bracketed qualifier."""
    return re.sub(r"\s*\(.*?\)", "", passage.split(": ", 1)[0]).lower().strip()


def evidence_signals(passages: Sequence[str], similarities: Sequence[float], top_k: int) -> dict:
    """``similarities`` holds the cosine similarity of each passage to the question."""
    order = np.argsort(-np.asarray(similarities, dtype=float), kind="stable")
    retrieved, rest = order[:top_k], order[top_k:]
    text = " ".join(passages[i] for i in retrieved).lower()
    found = {passages[i].split(": ", 1)[0] for i in retrieved}
    missing_link = 0.0
    for i in rest:  # best first, so the first match is the closest passage
        title = _title(passages[i])
        if passages[i].split(": ", 1)[0] not in found and len(title) > 3 \
                and re.search(rf"(?<!\w){re.escape(title)}(?!\w)", text):
            missing_link = max(0.0, float(similarities[i]))
            break
    return {"missing_link": missing_link, "tail": float(similarities[rest[0]]) if len(rest) else 0.0}


def fuzzy_score(missing_link, tail, multihop, params: dict = PARAMS) -> np.ndarray:
    """Routing scores from 0 (OP-RAG) to 100 (Long-Context), vectorised."""
    link, end, hops = (
        np.clip((np.atleast_1d(value).astype(float) - low) / (high - low), 0.0, 1.0)
        for value, (low, high) in ((missing_link, params["missing_link"]), (tail, params["tail"]),
                                   (multihop, params["multihop"])))
    long_context = np.maximum(link, np.minimum(end, hops))
    op_rag = np.maximum(np.minimum(1 - link, 1 - end), np.minimum(1 - link, 1 - hops))
    shape = np.maximum(np.minimum(long_context[:, None], _OUT_LC), np.minimum(op_rag[:, None], _OUT_RAG))
    total = shape.sum(axis=1)
    return np.where(total > 0, (shape * _Z).sum(axis=1) / np.where(total > 0, total, 1.0), 50.0)


class EvidenceFuzzyRouter:
    def __init__(self, analyzer=None):
        if analyzer is None:
            from src.analyzer.query_analyzer import QueryAnalyzer
            analyzer = QueryAnalyzer()
        self.analyzer = analyzer

    def route(self, query: str, passages: Sequence[str], similarities: Sequence[float], top_k: int) -> dict:
        signals = evidence_signals(passages, similarities, top_k)
        signals["multihop"] = self.analyzer.calculate_graded_multihop(query)
        score = float(fuzzy_score(**signals)[0])
        return {"score": round(score, 2), "decision": "Long-Context" if score > THRESHOLD else "OP-RAG",
                **signals}
