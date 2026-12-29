# Hybrid-RAG routing benchmark (v1)

`benchmark_v1.jsonl.gz` holds 400 questions for testing a router that sends
each query either to order-preserving RAG or to full-context generation.
It is built by `scripts/build_benchmark.py` (run in GitHub Actions by
`.github/workflows/build-benchmark.yml`); `benchmark_v1.manifest.json` records
the options, the SHA-256 of every source file and of the output, and summary
statistics. Rebuilding with the same options gives a byte-identical file.

## Sources and labels

| Label (`complexity`) | Expected route | Source | Items |
|---|---|---|---|
| `low` (single-hop) | OP-RAG | SQuAD v1.1 dev set (Rajpurkar et al., 2016) | 200 |
| `high` (multi-hop, `bridge`) | Long-Context | HotpotQA dev set, distractor setting (Yang et al., 2018) | 100 |
| `high` (multi-hop, `comparison`) | Long-Context | HotpotQA dev set, distractor setting | 100 |

The label comes from the source dataset, not from the authors, following the
single-hop versus multi-hop split used to evaluate query-complexity routing in
Adaptive-RAG (Jeong et al., 2024). Items are split 25% `dev` (for tuning the
router) and 75% `test` (reported once), stratified by label.

Only questions whose answer is a typed entity, number or date are kept
(HotpotQA yes/no questions are excluded), so a wrong answer of the same type
can be written for the poisoning test.

## Context

Every item has a context of at least about 4,000 tokens (counted as words x
1.33, so approximate): the gold passages (1 for SQuAD, 2 for HotpotQA), the
eight HotpotQA distractors of the question where available, and further
distractor paragraphs drawn from other SQuAD and HotpotQA items. No
distractor contains the answer string. Passage order is shuffled with a fixed
seed; `gold_passage_indices` gives the positions of the gold passages.

## Poisoning

Each single-hop and bridge item carries a `poison` passage: a copy of the gold
sentence that holds the answer, with the answer replaced by a wrong answer of
the same type, stated as plain fact (no "falsely" or similar label). This is
the corpus-substitution method of Longpre et al. (2021):

- numbers and dates are perturbed (years shifted by 1 to 15, counts scaled);
- named entities are replaced by another answer from the source datasets with
  the same spaCy entity label (`en_core_web_sm` 3.7.1, kept only when the
  label read in the sentence and the label of the answer alone agree); for
  coarse labels (ORG, FAC, LOC, EVENT, LAW, PRODUCT, WORK_OF_ART) the
  substitute must also share the answer's last word;
- the wrong answer never appears anywhere else in the item's context.

`evaluate.py --setting poisoned` inserts the passage at `poison.insert_at`.
Comparison questions have `poison: null`: their answer is one of two entities
named in the question, so an unrelated substitute makes no sense. They stay
clean in both settings, and poisoning is measured on the other 300 items.

Substitutes are generated automatically and some are odd (for example a person
substituted for a band that the tagger labelled as a person). The share of
plausible substitutes in a hand-checked sample is reported in
`docs/paper-readiness.md`.

## Fields

| Field | Meaning |
|---|---|
| `id`, `source`, `source_id` | item id and its id in the source dataset |
| `split` | `dev` or `test` |
| `complexity`, `hop_type` | `low`/`high`; `single`, `bridge` or `comparison` |
| `question`, `answers` | question and accepted answers (first is canonical) |
| `answer_type` | spaCy entity label of the answer |
| `passages` | list of `{title, text}` making up the context |
| `gold_passage_indices` | positions of the gold passages in `passages` |
| `approx_tokens` | approximate context length |
| `poison` | `{title, text, wrong_answer, method, insert_at}` or `null` |

## Licence and references

SQuAD v1.1 and HotpotQA are released under CC BY-SA 4.0, so this derived file
is shared under CC BY-SA 4.0 as well (the code in this repository stays MIT).

- Jeong, S., Baek, J., Cho, S., Hwang, S. J., & Park, J. C. (2024). Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity. *Proceedings of NAACL 2024*, 7036–7050. https://doi.org/10.18653/v1/2024.naacl-long.389
- Longpre, S., Perisetla, K., Chen, A., Ramesh, N., DuBois, C., & Singh, S. (2021). Entity-based knowledge conflicts in question answering. *Proceedings of EMNLP 2021*, 7052–7063. https://doi.org/10.18653/v1/2021.emnlp-main.565
- Rajpurkar, P., Zhang, J., Lopyrev, K., & Liang, P. (2016). SQuAD: 100,000+ questions for machine comprehension of text. *Proceedings of EMNLP 2016*, 2383–2392. https://doi.org/10.18653/v1/D16-1264
- Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). HotpotQA: A dataset for diverse, explainable multi-hop question answering. *Proceedings of EMNLP 2018*, 2369–2380. https://doi.org/10.18653/v1/D18-1259

## Version 2 (unseen questions)

`benchmark_v2.jsonl.gz` holds 600 further questions (300 single-hop, 150 bridge, 150
comparison) built by the same script with `--exclude data/benchmark/benchmark_v1.jsonl.gz
--seed 29`. It shares no question and no gold passage with version 1. All items are in the
`test` split and are kept for one test of the evidence router (`docs/router-v2-plan.md`).
Distractor passages may appear in both versions.

`benchmark_v1_retrieval.json` holds the retriever's similarity scores for version 1.
