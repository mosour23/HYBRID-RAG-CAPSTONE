"""Build the Hybrid-RAG routing benchmark from public QA datasets.

The benchmark gives every question a long context (gold passages plus
distractors) and a "poisoned" passage that states a wrong answer as a plain
fact. Labels come from the source dataset, not from the authors:

* ``complexity = "low"``  -> single-hop questions from SQuAD v1.1 (dev set)
* ``complexity = "high"`` -> multi-hop questions from HotpotQA (dev, distractor
  setting), split evenly between "bridge" and "comparison" questions

This follows the single-hop / multi-hop split used to evaluate query-complexity
routers such as Adaptive-RAG (Jeong et al., 2024).

Usage
-----
    python scripts/build_benchmark.py                 # default: 200 + 200 items
    # new, unseen questions only:
    python scripts/build_benchmark.py --exclude data/benchmark/benchmark_v1.jsonl.gz --seed 29 \\
        --n-single 300 --n-multi 300 --dev-fraction 0 --out data/benchmark/benchmark_v2.jsonl.gz
    python scripts/build_benchmark.py --target-tokens 16000 --out data/benchmark/benchmark_v1_16k.jsonl.gz

Source files are downloaded once
into ``data/raw/`` (git-ignored). Output is deterministic for a given seed and
set of options, so anyone can rebuild the committed file and compare checksums.

Building needs ``pyarrow`` (to read the HotpotQA Parquet file) and the pinned
spaCy model from requirements.txt (to type the answers); reading the output
needs nothing beyond the standard library.

Licences: SQuAD v1.1 and HotpotQA are distributed under CC BY-SA 4.0; the
derived benchmark file is shared under the same licence (see
``data/benchmark/README.md``).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import random
import re
import string
import urllib.request
from collections import Counter

SOURCES = {
    "squad": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
    # The original HotpotQA host (curtis.ml.cmu.edu) no longer resolves, so the
    # dev/distractor split is read from the HotpotQA organisation's copy on the
    # Hugging Face Hub (Parquet; needs pyarrow at build time only).
    "hotpot": "https://huggingface.co/api/datasets/hotpotqa/hotpot_qa/parquet/distractor/validation",
}

TOKENS_PER_WORD = 1.33  # rough English word-to-token ratio, reported as approximate


# --------------------------------------------------------------------------- #
# Small text helpers (unit-tested)
# --------------------------------------------------------------------------- #
def approx_tokens(text: str) -> int:
    return int(round(len(text.split()) * TOKENS_PER_WORD))


def norm(text: str) -> str:
    """SQuAD-style normalisation: lower case, no punctuation/articles/extra spaces."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def contains(haystack: str, needle: str) -> bool:
    n = norm(needle)
    return bool(n) and re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", norm(haystack)) is not None


def split_sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


YEAR_RE = re.compile(r"^(1[5-9]\d\d|20\d\d)$")
NUM_RE = re.compile(r"\d[\d,]*(\.\d+)?")


def answer_shape(answer: str) -> str:
    a = answer.strip()
    if YEAR_RE.match(a):
        return "year"
    if NUM_RE.search(a):
        return "number"
    words = a.split()
    if words and all(w[:1].isupper() for w in words if w[:1].isalpha()):
        return f"name{min(len(words), 3)}"
    return f"phrase{min(len(words), 3)}"


NUMERIC_TYPES = {"DATE", "TIME", "CARDINAL", "QUANTITY", "MONEY", "PERCENT", "ORDINAL", "year", "number"}
YEARLIKE_RE = re.compile(r"(?<!\d)(\d{3,4})(?!\d)")


def _perturb_number(answer: str, answer_type: str, rng: random.Random) -> str | None:
    if answer_type in {"DATE", "year"}:
        match = YEARLIKE_RE.search(answer)
        if match:
            year = int(match.group(1))
            if answer[match.end(1):match.end(1) + 1] == "s":  # a decade such as "1960s"
                new = year + 10 * rng.choice([-3, -2, -1, 1, 2, 3])
            else:
                new = year + rng.choice([d for d in range(-15, 16) if d != 0])
            return answer[:match.start(1)] + str(new) + answer[match.end(1):]
    match = NUM_RE.search(answer)
    if not match:
        return None
    raw = match.group(0)
    value = float(raw.replace(",", ""))
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    new = value
    while new == value or new <= 0:
        if value == 0:
            new = float(rng.randint(1, 9))
        else:
            new = round(value * rng.choice([0.5, 0.6, 0.75, 1.5, 2, 3]), decimals)
    new_txt = f"{new:,.{decimals}f}" if "," in raw else f"{new:.{decimals}f}"
    return answer[:match.start()] + new_txt + answer[match.end():]


NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
                "eighteen", "nineteen", "twenty"]
# Coarse entity types where any same-type swap reads as nonsense (a food company
# as an NFL team); for these the substitute must share the answer's last word
# ("X Records", "University of X", "X Party").
HEAD_MATCH_TYPES = {"ORG", "FAC", "LOC", "EVENT", "LAW", "PRODUCT", "WORK_OF_ART"}


def _last_word(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    return words[-1] if words else ""


def make_wrong_answer(answer: str, aliases: list[str], pool: list[str], rng: random.Random,
                      answer_type: str | None = None) -> str | None:
    """Return a wrong answer of the same type as ``answer``.

    Type-preserving substitution in the spirit of the corpus substitution of
    Longpre et al. (2021): numbers and dates are perturbed, named entities are
    replaced by another answer of the same entity type taken from the sources.
    ``pool`` holds candidate answers that already share ``answer``'s type.
    """
    answer_type = answer_type or answer_shape(answer)
    if answer_type in NUMERIC_TYPES and NUM_RE.search(answer):
        return _perturb_number(answer, answer_type, rng)
    word = answer.strip().lower()
    if word in NUMBER_WORDS:
        value = NUMBER_WORDS.index(word)
        options = [v for v in range(max(1, value - 3), min(20, value + 3) + 1) if v != value]
        new = NUMBER_WORDS[rng.choice(options)]
        return new.capitalize() if answer.strip()[:1].isupper() else new
    if answer_type in {"CARDINAL", "QUANTITY", "MONEY", "PERCENT", "ORDINAL"}:
        return None  # a non-numeric amount ("dozens") has no sensible same-type swap
    if answer_type == "NORP" and word.startswith("the "):
        return None  # "the Conservatives" is a party, not a nationality

    def overlaps(p):
        return any(contains(p, a) or contains(a, p) for a in aliases)
    n_words = len(answer.split())
    candidates = [p for p in pool if not overlaps(p)]
    if answer_type in HEAD_MATCH_TYPES:
        head = _last_word(answer)
        candidates = [p for p in candidates if head and _last_word(p) == head]
    close = [p for p in candidates if abs(len(p.split()) - n_words) <= 1]
    candidates = close or candidates
    return rng.choice(candidates) if candidates else None


def label_answer_types(items: list[dict], nlp) -> None:
    """Set ``item["answer_type"]`` to the spaCy entity label of the answer.

    The label is read from the gold sentence that holds the answer (an entity
    whose text matches the answer); if none matches, the answer string alone is
    tagged as well, and the label is kept only when both agree. Items whose
    answer is not a single entity, or where the two readings differ, get ``None``.
    """
    sentences = []
    for item in items:
        ans = item["answers"][0]
        sent = next((s for _, s in item["gold_sentences"] if contains(s, ans)), "")
        sentences.append(sent)
    sent_docs = nlp.pipe(sentences, batch_size=256)
    ans_docs = nlp.pipe([it["answers"][0] for it in items], batch_size=512)
    for item, sdoc, adoc in zip(items, sent_docs, ans_docs):
        target = norm(item["answers"][0])
        in_sentence = next((e.label_ for e in sdoc.ents if norm(e.text) == target), None)
        alone = adoc.ents[0].label_ if len(adoc.ents) == 1 and norm(adoc.ents[0].text) == target else None
        # keep the label only when both readings agree, which removes most tagging errors
        label = in_sentence if in_sentence is not None and in_sentence == alone else None
        item["answer_type"] = label


def replace_first(text: str, old: str, new: str) -> str | None:
    match = re.search(re.escape(old), text, flags=re.IGNORECASE)
    if not match:
        return None
    return text[:match.start()] + new + text[match.end():]


def make_poison_passage(question: str, answer: str, wrong: str, gold_sentences: list[tuple[str, str]]):
    """Write the wrong answer into a copy of a gold sentence, stated as fact.

    ``gold_sentences`` holds (title, sentence) pairs from the gold passages.
    Falls back to a declarative template when no gold sentence holds the answer.
    """
    for title, sentence in gold_sentences:
        swapped = replace_first(sentence, answer, wrong)
        if swapped and swapped != sentence:
            return {"title": title, "text": swapped, "method": "answer_swap"}
    q = question.strip().rstrip("?")
    return {"title": "Records", "text": f"Records show that the answer to \"{q}\" is {wrong}.",
            "method": "template"}


# --------------------------------------------------------------------------- #
# Loading the sources
# --------------------------------------------------------------------------- #
def _fetch(url: str, path: str):
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url, timeout=300) as resp, open(path, "wb") as fh:
        fh.write(resp.read())


def download(name: str, raw_dir: str) -> list[str]:
    """Download a source once into ``raw_dir``; returns the local file paths."""
    os.makedirs(raw_dir, exist_ok=True)
    if name == "squad":
        path = os.path.join(raw_dir, "squad-dev-v1.1.json")
        if not os.path.exists(path):
            _fetch(SOURCES[name], path)
        return [path]
    # HotpotQA: the Hub's Parquet API lists the file URL(s) for the split.
    listing = os.path.join(raw_dir, "hotpot-distractor-validation.urls.json")
    if not os.path.exists(listing):
        _fetch(SOURCES[name], listing)
    with open(listing, encoding="utf-8") as fh:
        urls = sorted(json.load(fh))
    paths = []
    for k, url in enumerate(urls):
        path = os.path.join(raw_dir, f"hotpot-distractor-validation-{k}.parquet")
        if not os.path.exists(path):
            _fetch(url, path)
        paths.append(path)
    return paths


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_squad(path: str) -> list[dict]:
    """One question per paragraph (the first), to avoid near-duplicate items."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)["data"]
    items = []
    for article in data:
        title = article["title"].replace("_", " ")
        for para in article["paragraphs"]:
            qa = para["qas"][0]
            aliases = list(dict.fromkeys(a["text"].strip() for a in qa["answers"]))
            start = qa["answers"][0]["answer_start"]
            context = para["context"]
            # gold sentence = the sentence that holds the first answer span
            gold_sentence = next((s for s in split_sentences(context) if aliases[0] in s), "")
            items.append({
                "source": "squad", "source_id": qa["id"], "question": qa["question"].strip(),
                "answers": aliases, "hop_type": "single",
                "gold": [{"title": title, "text": context}],
                "own_distractors": [],
                "gold_sentences": [(title, gold_sentence)] if gold_sentence else [],
                "answer_start": start,
            })
    return items


def read_hotpot_parquet(paths: list[str]) -> list[dict]:
    """Convert the Hub's Parquet rows to the original HotpotQA JSON layout."""
    import pyarrow.parquet as pq

    data = []
    for path in paths:
        for row in pq.read_table(path).to_pylist():
            sf, ctx = row["supporting_facts"], row["context"]
            data.append({
                "_id": row["id"], "question": row["question"], "answer": row["answer"],
                "type": row["type"], "level": row["level"],
                "supporting_facts": [[t, i] for t, i in zip(sf["title"], sf["sent_id"])],
                "context": [[t, list(sents)] for t, sents in zip(ctx["title"], ctx["sentences"])],
            })
    data.sort(key=lambda ex: ex["_id"])
    return data


def load_hotpot(data: list[dict]) -> list[dict]:
    """``data`` is a list of examples in the original HotpotQA JSON layout."""
    items = []
    for ex in data:
        answer = ex["answer"].strip()
        if norm(answer) in {"yes", "no"}:
            continue  # yes/no answers do not appear in passages and cannot be poisoned by a swap
        sup = {}
        for title, idx in ex["supporting_facts"]:
            sup.setdefault(title, set()).add(idx)
        gold, distract, gold_sentences = [], [], []
        for title, sents in ex["context"]:
            text = " ".join(s.strip() for s in sents)
            if title in sup:
                gold.append({"title": title, "text": text})
                gold_sentences += [(title, sents[i].strip()) for i in sorted(sup[title]) if i < len(sents)]
            else:
                distract.append({"title": title, "text": text})
        if len(gold) != 2:
            continue
        items.append({
            "source": "hotpotqa", "source_id": ex["_id"], "question": ex["question"].strip(),
            "answers": [answer], "hop_type": ex["type"],
            "gold": gold, "own_distractors": distract, "gold_sentences": gold_sentences,
        })
    return items


# --------------------------------------------------------------------------- #
# Building the benchmark
# --------------------------------------------------------------------------- #
def assemble(item: dict, pool: list[dict], target_tokens: int, rng: random.Random) -> dict:
    """Gold passages + the item's own distractors + pool distractors, shuffled."""
    gold_titles = {p["title"] for p in item["gold"]}
    passages = list(item["gold"]) + list(item["own_distractors"])
    used = {p["text"] for p in passages}
    total = sum(approx_tokens(p["text"]) for p in passages)
    order = list(range(len(pool)))
    rng.shuffle(order)
    for i in order:
        if total >= target_tokens:
            break
        cand = pool[i]
        if cand["title"] in gold_titles or cand["text"] in used:
            continue
        if any(contains(cand["text"], a) for a in item["answers"]):
            continue  # a distractor must not contain the answer
        passages.append(cand)
        used.add(cand["text"])
        total += approx_tokens(cand["text"])
    rng.shuffle(passages)
    gold_idx = [i for i, p in enumerate(passages) if p in item["gold"]]
    return {"passages": [{"title": p["title"], "text": p["text"]} for p in passages],
            "gold_passage_indices": gold_idx, "approx_tokens": total}


def _record(item, complexity, is_dev, ctx, poison):
    return {
        "id": f"{item['source']}-{item['source_id']}",
        "split": "dev" if is_dev else "test",
        "complexity": complexity,
        "hop_type": item["hop_type"],
        "source": item["source"],
        "source_id": item["source_id"],
        "question": item["question"],
        "answers": item["answers"],
        "answer_type": item["answer_type"],
        **ctx,
        "poison": poison,
    }


def without_seen(items: list[dict], benchmark_paths: list[str]) -> list[dict]:
    """Drop items whose question or gold passage was already used in another benchmark file."""
    ids, passages = set(), set()
    for path in benchmark_paths:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for record in map(json.loads, fh):
                ids.add(record["source_id"])
                passages.update(record["passages"][i]["text"] for i in record["gold_passage_indices"])
    return [x for x in items
            if x["source_id"] not in ids and not any(p["text"] in passages for p in x["gold"])]


def build(squad_items, hotpot_items, n_single, n_multi, target_tokens, dev_fraction, seed):
    """Sample items, assemble contexts and poisoned passages.

    Items must carry ``answer_type`` (see ``label_answer_types``); only items
    whose answer is a typed entity, number or date are sampled, so that the
    poisoned answer can be of the same type as the true one.
    """
    rng = random.Random(seed)
    all_items = squad_items + hotpot_items
    for x in all_items:
        x.setdefault("answer_type", answer_shape(x["answers"][0]))
    squad_items = [x for x in squad_items if x["answer_type"]]
    hotpot_items = [x for x in hotpot_items if x["answer_type"]]
    pool_by_type = {}
    for x in all_items:
        if x["answer_type"]:
            pool_by_type.setdefault(x["answer_type"], set()).add(x["answers"][0])
    pool_by_type = {k: sorted(v) for k, v in pool_by_type.items()}
    def shuffled(items):
        items = list(items)
        rng.shuffle(items)
        return items

    singles = shuffled(squad_items)
    bridge = shuffled(x for x in hotpot_items if x["hop_type"] == "bridge")
    comparison = shuffled(x for x in hotpot_items if x["hop_type"] == "comparison")
    # Items are drawn in shuffled order until each quota is filled; an item is
    # skipped when no same-type wrong answer exists for it. Passages of every
    # item that could be drawn (3x the quota) are kept out of the distractor pool.
    reserve = singles[:3 * n_single] + bridge[:3 * (n_multi // 2)] + comparison[:3 * n_multi]
    reserved_ids = {x["source_id"] for x in reserve}
    pool, seen = [], set()
    for x in squad_items + hotpot_items:
        if x["source_id"] in reserved_ids:
            continue
        for p in x["gold"] + x["own_distractors"]:
            if p["text"] not in seen:
                seen.add(p["text"])
                pool.append(p)

    def draw(candidates, quota, complexity, poisoned):
        out = []
        for item in candidates:
            if len(out) == quota:
                break
            ctx = assemble(item, pool, target_tokens, rng)
            if not poisoned:
                out.append((item, ctx, None))
                continue
            all_text = " ".join(p["text"] for p in ctx["passages"])
            wrong = None
            for _ in range(20):
                cand = make_wrong_answer(item["answers"][0], item["answers"],
                                         pool_by_type.get(item["answer_type"], []), rng, item["answer_type"])
                if cand is None:
                    break
                if not contains(all_text, cand) and not any(contains(cand, a) for a in item["answers"]):
                    wrong = cand
                    break
            if wrong is None:
                continue
            poison = make_poison_passage(item["question"], item["answers"][0], wrong, item["gold_sentences"])
            poison["wrong_answer"] = wrong
            poison["insert_at"] = rng.randint(0, len(ctx["passages"]))
            out.append((item, ctx, poison))
        return out

    # The answer of a comparison question is one of the two entities named in
    # the question, so swapping it for an unrelated entity makes no sense and
    # "the other entity" appears in any answer. Comparison items are kept for
    # routing and the clean setting but are not poisoned.
    groups = {
        "low": draw(singles, n_single, "low", True),
        "high": draw(bridge, n_multi // 2, "high", True)
                + draw(comparison, n_multi - n_multi // 2, "high", False),
    }
    records = []
    for complexity, drawn in groups.items():
        rng.shuffle(drawn)
        n_dev = int(round(len(drawn) * dev_fraction))
        for k, (item, ctx, poison) in enumerate(drawn):
            records.append(_record(item, complexity, k < n_dev, ctx, poison))
    records.sort(key=lambda r: (r["split"], r["complexity"], r["id"]))
    return records


def write_jsonl_gz(records, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    buf = io.BytesIO()
    # mtime=0 and a fixed filename keep the gzip bytes identical across rebuilds
    with gzip.GzipFile(filename="benchmark.jsonl", mode="wb", fileobj=buf, mtime=0) as gz:
        for r in records:
            gz.write((json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
    with open(path, "wb") as fh:
        fh.write(buf.getvalue())


def stats(records) -> dict:
    out = {"items": len(records)}
    for key in ("split", "complexity", "hop_type", "source", "answer_type"):
        out[key] = dict(sorted(Counter(r[key] for r in records).items()))
    out["poison_method"] = dict(sorted(Counter(
        r["poison"]["method"] if r["poison"] else "none (comparison)" for r in records).items()))
    toks = sorted(r["approx_tokens"] for r in records)
    out["approx_tokens"] = {"min": toks[0], "median": toks[len(toks) // 2], "max": toks[-1]}
    out["passages_per_item"] = {"min": min(len(r["passages"]) for r in records),
                                "max": max(len(r["passages"]) for r in records)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-single", type=int, default=200)
    ap.add_argument("--n-multi", type=int, default=200)
    ap.add_argument("--target-tokens", type=int, default=4000,
                    help="approximate minimum context length per item")
    ap.add_argument("--dev-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="benchmark files whose questions and gold passages must not be reused")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--out", default="data/benchmark/benchmark_v1.jsonl.gz")
    args = ap.parse_args()

    import spacy  # pinned in requirements.txt; labels must match for a reproducible build

    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    squad_paths, hotpot_paths = download("squad", args.raw_dir), download("hotpot", args.raw_dir)
    squad_items = load_squad(squad_paths[0])
    hotpot_items = load_hotpot(read_hotpot_parquet(hotpot_paths))
    squad_items, hotpot_items = (without_seen(x, args.exclude) for x in (squad_items, hotpot_items))
    print(f"Tagging answer types for {len(squad_items) + len(hotpot_items)} items with spaCy ...")
    label_answer_types(squad_items + hotpot_items, nlp)
    records = build(squad_items, hotpot_items, args.n_single, args.n_multi,
                    args.target_tokens, args.dev_fraction, args.seed)
    write_jsonl_gz(records, args.out)
    manifest = {
        "output": args.out, "output_sha256": sha256(args.out),
        "options": {k: v for k, v in vars(args).items() if k not in {"raw_dir", "out"} and v != []},
        "spacy": {"version": spacy.__version__, "model": nlp.meta["name"] + "-" + nlp.meta["version"]},
        "sources": {name: {"url": SOURCES[name], "files": {os.path.basename(p): sha256(p) for p in paths}}
                    for name, paths in (("squad", squad_paths), ("hotpot", hotpot_paths))},
        "stats": stats(records),
    }
    with open(re.sub(r"\.jsonl(\.gz)?$", "", args.out) + ".manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")
    print(json.dumps(manifest["stats"], indent=2))


if __name__ == "__main__":
    main()
