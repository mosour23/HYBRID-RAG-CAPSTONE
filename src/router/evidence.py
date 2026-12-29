"""Signals read from the retrieved passages, before any LLM call.

``conflict``   two retrieved passages say nearly the same thing but differ in a
               name, number or date (0 = no such pair, 1 = a word-for-word copy
               apart from the difference).
``coverage``   share of the question's content words found in the retrieved passages.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"\w+(?:[.,]\d+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_STOP = set("""a an and are as at be been but by did do does for from had has have he her his how in into is it
its of on or she that the their them they this to was were what when where which who whom whose why will with
would you your there than then also both between after before during about""".split())


def content_words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text) if w.lower() not in _STOP]


def _stem(word: str) -> str:
    word = word.lower()
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 4:
            return word[:-len(ending)]
    return word


def _is_specific(word: str) -> bool:
    return word[0].isupper() or any(ch.isdigit() for ch in word)


def _sentences(passage: str) -> list[list[str]]:
    return [words for s in _SENTENCE.split(passage) if len(words := content_words(s)) >= 4]


def _pair_conflict(a: list[str], b: list[str]) -> float:
    left, right = {w.lower() for w in a}, {w.lower() for w in b}
    only_left = [w for w in a if w.lower() not in right]
    only_right = [w for w in b if w.lower() not in left]
    # Both sides must state something specific that the other does not.
    if not any(map(_is_specific, only_left)) or not any(map(_is_specific, only_right)):
        return 0.0
    return len(left & right) / min(len(left), len(right))


def conflict(passages: list[str]) -> float:
    split = [_sentences(p.split(": ", 1)[-1]) for p in passages]
    return max((_pair_conflict(a, b) for i in range(len(split)) for j in range(i)
                for a in split[i] for b in split[j]), default=0.0)


def coverage(question: str, passages: list[str]) -> float:
    asked = {_stem(w) for w in content_words(question)}
    found = {_stem(w) for p in passages for w in content_words(p)}
    return len(asked & found) / len(asked) if asked else 1.0
