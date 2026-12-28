# Dynamic Hybrid-RAG with Fuzzy Logic Routing

Master's capstone project (MSc Artificial Intelligence, Asia Pacific University).

Each query is scored by a spaCy-based **Query Analyzer** (semantic density and
multi-hop requirement). A **fuzzy logic controller** (scikit-fuzzy, Mamdani)
turns the two scores into a routing score and sends the query to one of two
pipelines:

- **OP-RAG**: FAISS retrieval over `all-MiniLM-L6-v2` embeddings, retrieved
  chunks kept in their original corpus order, then an LLM on Groq
  (`GROQ_MODEL`, default `openai/gpt-oss-20b`; the thesis used Llama 3.1 8B,
  which Groq retired on 16 August 2026).
- **Long-Context**: the whole corpus is placed in one prompt with instructions
  to ignore contradictory (poisoned) statements.

See `Diagram.md` for the flow and `docs/paper-readiness.md` for known
limitations and the plan for a publishable version.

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
| `python scripts/build_benchmark.py` | Rebuilds the public benchmark (needs internet, `pyarrow` and the spaCy model); see `data/benchmark/README.md` | No |
| `python generate_benchmark_dataset.py` | Rebuilds the original 7-question thesis set `data/test_dataset.json` | No |
| `python scripts/check_groq.py` | Checks the Groq connection | Yes |

## Project layout

- `src/analyzer/` – query features (semantic density, multi-hop requirement)
- `src/router/` – fuzzy logic controller
- `src/pipelines/` – OP-RAG and Long-Context strategies and the factory
- `src/evaluation/metrics.py` – KPR (key-point recall with poison rejection), exact match, token F1, attack success
- `data/benchmark/` – public routing benchmark (CC BY-SA 4.0) and its datasheet
- `evaluate.py` – experiment runner
- `tests/` – unit tests, run in GitHub Actions

## License

MIT. See `LICENSE`.
