# Dynamic Hybrid-RAG with Fuzzy Logic Routing

Master's capstone project (MSc Artificial Intelligence, Asia Pacific University).

Each query is scored by a spaCy-based **Query Analyzer** (semantic density and
multi-hop requirement, meaning how likely the question is to need facts from
several passages). A **fuzzy logic controller** (Mamdani) turns the two scores
into a routing score and sends the query to one of two pipelines:

- **OP-RAG**: FAISS retrieval over `all-MiniLM-L6-v2` embeddings, retrieved
  chunks kept in their original corpus order, then an LLM on Groq
  (`GROQ_MODEL`, default `openai/gpt-oss-20b`; the thesis used Llama 3.1 8B,
  which Groq retired on 16 August 2026).
- **Long-Context**: the whole corpus is placed in one prompt with instructions
  to ignore contradictory (poisoned) statements.

There are two versions of the router: the thesis router, which counts indicator
words, and the graded router used for the paper, which scores grammatical cues.

## Where to start

1. This page.
2. [`Diagram.md`](Diagram.md): the flow of one question through the system.
3. [`docs/paper-readiness.md`](docs/paper-readiness.md): known limitations,
   fixes, and the plan for a publishable version.
4. [`data/benchmark/README.md`](data/benchmark/README.md): how the public
   benchmark was built.

## Routing results

Share of questions sent to the expected pipeline, on the 300 test questions of
the public benchmark:

| Router | Accuracy |
|---|---|
| Thesis fuzzy router | 57.7% |
| Graded score with one threshold | 81.3% |
| Graded fuzzy router (paper) | 81.3% |
| Logistic regression on the same cues (trained) | 82.0% |
| Logistic regression on the cues plus question length (trained) | 83.7% |

The graded fuzzy router is readable and its cue weights are set by hand; only
its breakpoints were tuned, on the 100 development questions. It is not more
accurate than a single threshold. The results of all routers and the tuned
thresholds and breakpoints are in
[`docs/results/router_v1.json`](docs/results/router_v1.json). The file does not
hold the full logistic regression models; `scripts/router_experiments.py` refits
them from the development questions. These numbers cover routing only, not the
quality of the answers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt   # includes the spaCy model and pytest
```

Create a `.env` file (it is git-ignored) with your Groq key:

```
GROQ_API_KEY=your_key_here
# optional, for cost estimates
GROQ_INPUT_COST_PER_1M_TOKENS=
GROQ_OUTPUT_COST_PER_1M_TOKENS=
```

## Run

| Command | What it does | Needs API key |
|---|---|---|
| `pytest` | Unit tests | No |
| `python evaluate.py --routing-only` | Router accuracy against the dataset labels | No |
| `python evaluate.py --runs 5` | Full evaluation of OP-RAG, Long-Context and Hybrid; raw results saved to `results/` | Yes |
| `python main.py` | Small end-to-end demo | Yes |
| `streamlit run app.py` | Chat demo | Yes |
| `python evaluate.py --benchmark data/benchmark/benchmark_v1.jsonl.gz --split test --routing-only` | Router accuracy on the public benchmark (400 SQuAD and HotpotQA questions) | No |
| `python evaluate.py --benchmark data/benchmark/benchmark_v1.jsonl.gz --split test --setting poisoned --runs 3` | Full evaluation on the benchmark with poisoned passages | Yes |
| GitHub Actions > "LLM evaluation" > Run workflow | Same full evaluation in the cloud, with Llama 3.1 8B on GitHub's machines (`local`) or a Groq model (`groq`); results are uploaded as an artifact | Only for `groq` (repository secret `GROQ_API_KEY`) |
| `python scripts/router_experiments.py --final --out docs/results/router_v1.json` | Compares all routers and rebuilds the results file above | No |
| `python scripts/build_benchmark.py` | Rebuilds the public benchmark (needs internet, `pyarrow` and the spaCy model); see `data/benchmark/README.md` | No |
| `python generate_benchmark_dataset.py` | Rebuilds the original 7-question thesis set `data/test_dataset.json` | No |
| `python scripts/check_groq.py` | Checks the Groq connection | Yes |

## Project layout

- `src/analyzer/` – query features (semantic density, multi-hop requirement)
- `src/router/` – thesis router (`fuzzy_controller.py`) and graded router for the paper (`graded_router.py`, tuned values in `graded_params.json`)
- `src/pipelines/` – OP-RAG and Long-Context strategies and the factory
- `src/router/evidence_router.py` – fuzzy router that also reads the retrieved passages; design and test plan in `docs/router-v2-plan.md`; results on 600 unseen questions in `docs/results/router-v2-unseen.md`
- `src/evaluation/metrics.py` – KPR (key-point recall with poison rejection), exact match, token F1
- `src/evaluation/grading.py` – grades the final answer on the benchmark: correct, gave only the poisoned answer, or gave both as true (`scripts/check_grading.py` compares it with a reading of 200 answers)
- `data/benchmark/` – public routing benchmark (CC BY-SA 4.0) and its datasheet
- `data/test_dataset.json` – original 7-question thesis set, kept for reference
- `docs/` – paper readiness review and final results
- `evaluate.py` – experiment runner
- `scripts/` – benchmark builder, router comparison and small helper tools
- `app.py`, `main.py` – chat demo and small command-line demo
- `tests/` – unit tests, run in GitHub Actions

## License

The code is MIT (see `LICENSE`). The benchmark in `data/benchmark/` is CC BY-SA 4.0,
because it is derived from SQuAD and HotpotQA.
