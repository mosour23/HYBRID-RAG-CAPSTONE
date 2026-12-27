"""Graded fuzzy router (paper version).

Same Mamdani design as ``FuzzyLogicController`` (two inputs, three triangular
terms each, five rules, centroid defuzzification, threshold 50), with two
changes:

* the multi-hop input is the continuous score from
  ``QueryAnalyzer.graded_multihop`` instead of the 0 / 0.5 / 1 keyword count;
* the membership functions of each input are set by three breakpoints
  ``c1 < c2 < c3``: low = (0, 0, c2), moderate = (c1, c2, c3), high = (c2, 1, 1).
  The breakpoints are tuned on the benchmark's dev split only
  (``scripts/router_experiments.py``) and stored in ``graded_params.json``.

``mamdani_scores`` is a vectorised NumPy version of the same inference used
for tuning; tests check that it agrees with the scikit-fuzzy controller.
"""
from __future__ import annotations

import json
import os

import numpy as np

PARAMS_PATH = os.path.join(os.path.dirname(__file__), "graded_params.json")
DEFAULT_PARAMS = {"sd": [0.2, 0.5, 0.8], "mhr": [0.3, 0.5, 0.7], "threshold": 50.0}

_Z = np.arange(0, 101, 1.0)


def _tri(x, a, b, c):
    """Triangular membership, vectorised over ``x``; handles a == b or b == c."""
    x = np.asarray(x, dtype=float)
    left = np.where(b > a, (x - a) / (b - a if b > a else 1.0), (x >= b).astype(float))
    right = np.where(c > b, (c - x) / (c - b if c > b else 1.0), (x <= b).astype(float))
    return np.clip(np.minimum(left, right), 0.0, 1.0)


def _terms(x, c):
    c1, c2, c3 = c
    return _tri(x, 0.0, 0.0, c2), _tri(x, c1, c2, c3), _tri(x, c2, 1.0, 1.0)


def mamdani_scores(sd, mhr, params: dict) -> np.ndarray:
    """Routing scores (0-100) for arrays of inputs, using the thesis rule base."""
    sd, mhr = np.atleast_1d(sd).astype(float), np.atleast_1d(mhr).astype(float)
    sd_l, sd_m, sd_h = _terms(sd, params["sd"])
    mh_l, mh_m, mh_h = _terms(mhr, params["mhr"])
    rag = np.maximum.reduce([np.minimum(sd_l, mh_l), np.minimum(sd_m, mh_l), np.minimum(sd_l, mh_m)])
    lc = np.maximum(np.maximum(sd_h, mh_h), np.minimum(sd_m, mh_m))
    out_rag = _tri(_Z, 0.0, 0.0, 60.0)
    out_lc = _tri(_Z, 40.0, 100.0, 100.0)
    agg = np.maximum(np.minimum(rag[:, None], out_rag[None, :]), np.minimum(lc[:, None], out_lc[None, :]))
    total = agg.sum(axis=1)
    return np.where(total > 0, (agg * _Z[None, :]).sum(axis=1) / np.where(total > 0, total, 1.0), 50.0)


def load_params(path: str = PARAMS_PATH) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    return dict(DEFAULT_PARAMS)


class GradedFuzzyRouter:
    """Routes a query with the graded features and the tuned membership functions."""

    def __init__(self, analyzer=None, params: dict | None = None):
        if analyzer is None:
            from src.analyzer.query_analyzer import QueryAnalyzer
            analyzer = QueryAnalyzer()
        self.analyzer = analyzer
        self.params = params or load_params()

    def route_features(self, features: dict) -> dict:
        sd = features["semantic_density"]
        mhr = self.analyzer.graded_multihop(features)
        score = float(mamdani_scores(sd, mhr, self.params)[0])
        decision = "Long-Context" if score > self.params.get("threshold", 50.0) else "OP-RAG"
        return {"score": round(score, 2), "decision": decision,
                "semantic_density": sd, "multihop_req": mhr}

    def route(self, query: str) -> dict:
        return self.route_features(self.analyzer.extract_features(query))
