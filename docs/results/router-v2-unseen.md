# Evidence router on 600 unseen questions, 29 December 2026

- Model: Llama 3.1 8B Instruct, 4-bit copy (Q4_K_M), temperature 0, one run per question, code at commit 4425d78
- Run: [all 600 questions](https://github.com/mosour23/HYBRID-RAG-CAPSTONE/actions/runs/52499486136), clean and poisoned; no question failed or was repeated
- Plan fixed before the run: `docs/router-v2-plan.md`. Tables and tests: `scripts/compare_routers.py`

## Main test: is the router better than random choice at the same share?

| | Router | Random choice | Difference | p (one-sided) | Holm-adjusted p |
|---|---|---|---|---|---|
| Clean text | 81.0% | 79.3% | +1.7 points | 0.008 | **0.016** |
| Poisoned text | 65.7% | 65.3% | +0.4 points | 0.398 | 0.398 |

The router beats random choice on clean text, but not on poisoned text. The clean gain
is much smaller than the design estimate on benchmark v1 (+4.7 points).

## All policies

| Policy | Correct, clean | Tokens, clean | Correct, poisoned | Tokens, poisoned |
|---|---|---|---|---|
| Always OP-RAG | 468 (78.0%) | 674 | 378 (63.0%) | 623 |
| Always Long-Context | 496 (82.7%) | 4,882 | 429 (71.5%) | 4,980 |
| Question-only router (old) | 491 (81.8%) | 2,892 | 398 (66.3%) | 2,879 |
| **Evidence router (new)** | 486 (81.0%) | 1,885 | 394 (65.7%) | 1,838 |
| OP-RAG, then Long-Context if no answer | 482 (80.3%) | 895 | 388 (64.7%) | 814 |
| Evidence router, then Long-Context if no answer | 491 (81.8%) | 1,956 | 398 (66.3%) | 1,927 |

New router against each alternative (exact McNemar, not adjusted):

| Against | Clean | Poisoned |
|---|---|---|
| Always OP-RAG | p = 0.003, new router better | p = 0.020, new router better |
| Always Long-Context | p = 0.17, no clear difference | p = 0.002, Long-Context better |
| Question-only router (old) | p = 0.44, no clear difference | p = 0.67, no clear difference |
| OP-RAG, then Long-Context if no answer | p = 0.58, no clear difference | p = 0.43, no clear difference |

"No clear difference" does not show that two policies are equally good.

## What can and cannot be claimed

- On clean text the router chooses better than chance. It used 61% fewer tokens than
  always Long-Context and 35% fewer than the old router.
- It is not shown to be more accurate than the old router. The old router also beat
  random choice on clean text here (p = 0.031, not adjusted), which it did not do on
  the 300 held-out questions of v1. It did not on poisoned text (p = 0.86).
- The simple fallback (ask OP-RAG first, use Long-Context only when it gives no
  answer) comes close at less than half the tokens. The paper has to report this baseline.
- On poisoned text none of the routing policies comes near always Long-Context.

## Check of the automatic scores

Claude read 100 randomly drawn scores (seed 20261229): 93 agree, 6 are too strict
(for example "Bonnie Prince Charlie" for Charles Edward Stuart) and 1 is too lenient.
A human check is still needed.

After seeing the results, Claude also read the 78 clean questions where only one
pipeline was marked correct, without seeing the routes. Accepting the 9 clear
equivalents gives 82.0% against 80.2% for random choice (p = 0.003), so the clean
result does not depend on these errors. This check was not part of the plan. It does
not cover questions where both pipelines were marked wrong, or poisoned text.
