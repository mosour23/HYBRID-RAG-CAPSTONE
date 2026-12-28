import importlib.util
import json
import pathlib

SPEC = importlib.util.spec_from_file_location(
    "summarize_results", pathlib.Path(__file__).parent.parent / "scripts" / "summarize_results.py")
summarize = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarize)


def test_mcnemar_and_wilson():
    assert summarize.mcnemar(0, 0) == 1.0
    assert abs(summarize.mcnemar(0, 6) - 0.03125) < 1e-9
    low, high = summarize.wilson(25, 50)
    assert round(low, 2) == 0.37 and round(high, 2) == 0.63


def test_merges_the_files_of_all_jobs(tmp_path):
    for part, (rag, lc) in enumerate([(1.0, 0.0), (1.0, 1.0)]):
        folder = tmp_path / str(part)
        folder.mkdir()
        rows = [{"id": f"q{part}", "run": 1, "system": system, "setting": "clean", "model": "m",
                 "hop_type": "single", "route": "OP-RAG", "expected_route": "OP-RAG", "correct": hit,
                 "marked": True, "poison_only": None, "poison_both": None, "latency": 1.0,
                 "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
                for system, hit in (("RAG", rag), ("LC", lc), ("Hybrid", rag))]
        (folder / "cases_x.jsonl").write_text("\n".join(map(json.dumps, rows)))
    text = summarize.report(summarize.load(tmp_path))
    assert "clean: 2 questions" in text
    assert "Always OP-RAG | 2/2 = 100%" in text and "Always Long-Context | 1/2 = 50%" in text
