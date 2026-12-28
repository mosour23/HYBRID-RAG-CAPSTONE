# Paper readiness review

This note records where the project stands as a basis for a research paper:
what works, what does not, the main problems, and the changes needed before
the results can be published.

## What works

- Clear modular design: analyzer, fuzzy router and two retrieval strategies
  behind one interface (`RetrievalStrategy`) with a factory.
- The Mamdani controller is fully specified (membership functions and five
  rules), so the routing method can be described exactly in a paper.
- OP-RAG keeps retrieved chunks in their original corpus order, matching the
  order-preserving idea it is named after.
- Token usage and Time-To-First-Token are recorded for every call.
- No secrets in the repository history; the Groq key is read from `.env`.

## Problems found in the thesis version (now fixed)

| Problem | Effect on results | Fix |
|---|---|---|
| The evaluation ran both pipelines on every query and never called the router | The hybrid system itself was never measured | `evaluate.py` now reports routing accuracy, a confusion matrix and a "Hybrid" row |
| KPR treated alternative phrasings as separate required points and counted refuted poison terms as leaks | Correct answers scored 20–50% | Key points accept alternatives; a poison term only counts when it is asserted, not refuted |
| OP-RAG's timer started after retrieval | RAG latency was under-reported compared with Long-Context | TTFT now starts when the query arrives; end-to-end latency is also recorded |
| Single run per query | No variance, so differences cannot be tested | `--runs N` with mean and standard deviation; raw results saved as JSON |
| The chat app crashed on every message after the token-usage change, and its Long-Context route had no context | Demo unusable | Fixed |
| Tests never ran in CI; unpinned dependencies; missing spaCy model silently routed everything to OP-RAG | Results hard to reproduce | Tests in `tests/`, pinned spaCy model, loud failure if it is missing |

Numbers produced by the new `evaluate.py` will differ from the thesis tables,
because the metric and timing changed. Report the new numbers.

## Main research limitations (not fixed by code changes alone)

1. **The router is close to a keyword rule.** The multi-hop score can only take
   the values 0, 0.5 and 1 (count of indicator words divided by 2, capped at
   1). With these rules, two indicator words always give Long-Context, none
   gives OP-RAG unless semantic density is at least about 0.72 (rare), and one
   gives Long-Context only if density is at least about 0.29. Words are matched
   exactly, so "compared" is not counted. The fuzzy layer therefore adds little
   beyond a threshold rule, and a reviewer will ask why fuzzy logic is needed.
   Measured with `python evaluate.py --routing-only` on the current dataset
   (CI run, Dec 27 2026): routing accuracy 4/7 (57.1%). All three "low" queries
   go to OP-RAG, but only one of the four "high" queries reaches Long-Context.
2. **The dataset is small and hand-written.** Nine corpus passages and seven
   queries cannot support statistical claims. The items were written for this
   project. `generate_benchmark_dataset.py` used to describe them as "CLADDER &
   HaluEval subsets"; that label was wrong and was corrected on 28 Dec 2026.
   The paper must describe them accurately.
3. **"Long-Context" is not long.** The whole corpus is roughly 600 tokens, so
   the experiment does not test the long-context regime the paper is about.
4. **Both pipelines use the same model.** The comparison is between two prompting
   strategies on Llama 3.1 8B, which should be stated plainly.
5. **Noise filtering is prompt-only.** `_filter_adversarial_noise` does not
   remove text; any claim about filtering must describe the prompt approach.
6. **Fixed `top_k = 2`.** Some multi-hop questions need three passages (the RSA
   question), so OP-RAG cannot answer them fully by design.
7. **Latency is measured over a public API.** Network time dominates; report it
   as such or measure with a local model.

## Changes that would make the work publishable

1. **Router design**
   - Make the multi-hop score continuous: lemmatise tokens, count
     dependency-based clauses, comparison and causal markers, and normalise by
     query length.
   - Compare the fuzzy router with simple baselines: always OP-RAG, always
     Long-Context, a single threshold on the same features, and a small
     classifier (for example logistic regression) trained on the same features.
   - Run an ablation of the membership functions and rules.
2. **Data**
   - Use public benchmarks with known answers and complexity: single-hop
     (Natural Questions) and multi-hop (HotpotQA, 2WikiMultiHopQA, MuSiQue);
     LongBench for long inputs.
   - Build the poisoning test with a documented method and inject a fixed
     share of contradictory passages.
   - Several hundred queries at least, with a held-out split for any tuning.
3. **Metrics**
   - Keep KPR, and add standard answer metrics (exact match and token F1),
     routing accuracy, and cost per query.
   - Check a sample of KPR scores by hand and report agreement.
4. **Experimental protocol**
   - Temperature 0, 3–5 repeated runs, mean ± SD, and a paired significance
     test between systems.
   - Report the accuracy/latency/cost trade-off of Hybrid against both fixed
     pipelines; this is the paper's main claim.
5. **Related work to position against** (check each source before citing):
   order-preserving RAG (Yu et al., 2024, "In Defense of RAG in the Era of
   Long-Context Language Models"); Self-Route (Li et al., 2024, "Retrieval
   Augmented Generation or Long-Context LLMs? A Comprehensive Study and Hybrid
   Approach"); Adaptive-RAG (Jeong et al., 2024); knowledge poisoning attacks
   on RAG (Zou et al., PoisonedRAG).
6. **Reproducibility**
   - After a working install, run `pip freeze > requirements-lock.txt` and
     commit it with the results JSON files used for the paper's tables.

## Public benchmark (v1, Dec 2026)

`data/benchmark/benchmark_v1.jsonl.gz` replaces the 7 hand-written questions
for the paper (the old file stays for reference). See
`data/benchmark/README.md` for how it is built.

- 400 questions: 200 single-hop from SQuAD v1.1 (label `low`), 100 bridge and
  100 comparison questions from HotpotQA (label `high`); 100 dev, 300 test.
- Each context is at least about 4,000 tokens (gold passages plus distractors
  that never contain the answer), so "Long-Context" now means a long prompt.
- Poisoned setting: 300 items (single-hop and bridge) get a passage that states
  a wrong answer of the same type as fact, built by corpus substitution
  (Longpre et al., 2021). Comparison items are not poisoned.
- Hand check of 50 random poisoned items (Dec 27 2026): 46 had a substitute of
  the right type. Three type errors came from the spaCy entity tagger (a
  person or a football club put in for a group or a place, and a place for a
  person's name), and one wrong decade ("1971s") was a builder bug that is now
  fixed. Report this check, or repeat it on the final file, in the paper.
- New metrics in `evaluate.py`: exact match, token F1, answer containment and
  attack success (share of poisoned items where the wrong answer is asserted),
  plus balanced routing accuracy and accuracy per question type.
- Current (thesis) router on the benchmark, CI run of Dec 27 2026: dev 57/100
  (57.0%), test 173/300 (57.7%, balanced 57.7%). It sends 148 of 150 test
  single-hop questions to OP-RAG, but only 5 of 73 bridge and 20 of 77
  comparison questions to Long-Context. This confirms the keyword-like
  behaviour described above on public data and is the baseline the graded
  router has to beat.

## Graded router (Dec 2026)

The keyword multi-hop score was replaced by a graded score built from lemma,
part-of-speech and dependency cues (comparison words, "A or B" choices,
conjuncts joining names or clauses, embedded clauses, nested prepositional
phrases, entities described through another entity, extra entities). The
weights are set by hand; the membership-function breakpoints were tuned on the
dev split by grid search and frozen in `src/router/graded_params.json`. The
cue set was revised once after reading dev errors; the test split was run only
after the design was frozen. Full numbers:
[`docs/results/router_v1.json`](results/router_v1.json), produced by
`scripts/router_experiments.py --final`. The file is the original output of the
[CI run of 27 Dec 2026](https://github.com/mosour23/HYBRID-RAG-CAPSTONE/actions/runs/52135585574).
A rerun on 28 Dec 2026 gave identical results except for the timings, which
vary with the machine (parsing took 3.4 to 6.6 ms per query across CI runs).

Test split (300 questions), routing accuracy (balanced accuracy is the same
because the classes are equal in size):

| Router | Accuracy | Single-hop | Bridge | Comparison |
|---|---|---|---|---|
| Thesis fuzzy router | 57.7% | 98.7% | 6.8% | 26.0% |
| Question length only (threshold tuned on dev) | 71.7% | 75.3% | 86.3% | 50.6% |
| Graded score, one threshold | 81.3% | 81.3% | 65.8% | 96.1% |
| Graded fuzzy router, untuned breakpoints | 80.3% | 86.7% | 53.4% | 93.5% |
| **Graded fuzzy router, tuned breakpoints** | **81.3%** | 82.0% | 64.4% | 96.1% |
| Logistic regression on the same cues | 82.0% | 84.7% | 67.1% | 90.9% |
| Logistic regression on the cues plus length | 83.7% | 84.7% | 74.0% | 90.9% |

What this means for the paper:

- The graded cues lift routing accuracy from 57.7% to 81.3% with no LLM call
  and about 4 ms of spaCy parsing per query (the fuzzy inference itself takes
  about 0.001 ms).
- The fuzzy layer matches a single threshold on the graded score and is about
  1 to 2 points below a trained logistic regression; with 300 questions these
  gaps are probably not significant (a McNemar test on the saved predictions
  should be added). The honest claim is "interpretable and training-free at
  little cost in accuracy", not "fuzzy logic beats learned routers".
- Semantic density does not separate the classes (dev means 0.13 to 0.18), so
  the second input contributes little; say so, or replace it in a later
  version.
- Bridge questions phrased without explicit cues ("What empire was Aleksei Gen
  born into?") remain the main error; they need knowledge of the entity, which
  lexical cues cannot provide.
- Question length alone reaches 71.7% because HotpotQA questions are longer
  than SQuAD questions. Report it as a baseline so the reader sees how much of
  the signal is style.

## Answer grading (Dec 2026)

The first scoring searched the whole reply for the correct and the poisoned
answer. That fails for a model that reasons step by step: it quotes the false
passage and then rejects it. In the 50-question pilot (Llama 3.1 8B, dev split)
it flagged 27 of 39 poisoned Long-Context replies, while a reading of the
replies found 5 that adopted the wrong answer.

`src/evaluation/grading.py` grades only the final answer. The benchmark prompts
now ask for a last line `Final answer: ...`, so results from before this change
cannot be mixed with later ones. Replies without that line are graded on their
concluding sentence and counted separately ("Marked final answer" in the tables).

Agreement with the reading of the 200 pilot replies (100 per pipeline), from
`python scripts/check_grading.py`:

| | Before | Now |
|---|---|---|
| Correct or not | 169/200 | 188/200 |
| Poisoning, 78 poisoned replies | 54/78 | 77/78 |

Limits to report: the replies were read once, by Claude and not by a human
annotator; the rules were written after seeing these same replies, so agreement
on new replies may be lower; and the pilot replies predate the `Final answer:`
line, so only the fallback was tested. Most remaining errors are comparison
questions where the concluding sentence names both options. A person should
check a random sample of the full run by hand.
