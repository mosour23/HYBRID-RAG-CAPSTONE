# Evidence router: design and test plan

Written on 29 December 2026, before any of the 600 test questions was run.

## Why a new router

On the held-out questions of benchmark v1 the question-only fuzzy router was no
better than sending the same number of randomly chosen questions to Long-Context
(82.3% against 81.6% on clean text). It recognises single-hop and multi-hop
questions well, but that label hardly predicts which pipeline answers correctly.

What does predict it on v1 is whether the four retrieved passages are complete.
When every gold passage was retrieved, OP-RAG and Long-Context were equally good
on clean text (both 87%). When one was missing (56 of 400 questions), OP-RAG fell
to 38% and Long-Context to 70%.

## The router

`src/router/evidence_router.py`: a Mamdani fuzzy system with three inputs
(missing link, tail similarity, multi-hop score) and four rules. It runs after
retrieval and before any LLM call. Rules, breakpoints and the threshold of 50 were
set on the 400 questions of v1, including v1's former test split, which is now
design data. `python scripts/design_evidence_router.py` reproduces the choice and
its cross-validated estimate: 4.7 points above random choice on clean text and
3.4 points in the poisoned setting.

## The test

- **Questions:** `data/benchmark/benchmark_v2.jsonl.gz`, 600 questions (300
  single-hop, 150 bridge, 150 comparison) that share no question and no gold
  passage with v1. Both files come from the same source datasets.
- **Model and prompts:** as in the v1 run (Llama 3.1 8B Instruct, Q4_K_M,
  temperature 0, one run, `Final answer:` line).
- **Main test:** is the new router better than random choice with the same share of
  questions sent to Long-Context? One-sided permutation test on correct answers, on
  clean and poisoned text, Holm-adjusted over the two, 5% level.
- **Secondary comparisons** (exact McNemar, not adjusted, reported whatever they
  show): always OP-RAG, always Long-Context, the old router, and "OP-RAG, then
  Long-Context if OP-RAG has no answer", which follows the idea of Self-Route
  (Li et al., 2024). The new router followed by the same fallback is also reported.
- **Rules:** nothing in the router, prompts, scoring or this plan changes after the
  run starts. The questions are run once; only calls lost to a technical failure are
  repeated. The result is reported even if the router does not beat random choice.

`scripts/compare_routers.py` contains exactly these comparisons.

## Known limits

- The missing-link signal needs passages with titles.
- The router was designed for four retrieved passages and this embedding model.
- Better retrieval (more passages or a second search step) might remove the same
  errors without Long-Context; this test does not cover that.
