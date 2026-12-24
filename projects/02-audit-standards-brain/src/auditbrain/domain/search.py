"""Exact-word scoring (BM25) and the fusion that combines it with search by meaning."""

from __future__ import annotations

import math
import re
from collections import Counter

# Keeps identifiers whole: "3.18", "GAO-24-106786", "SOX-404".
_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "may",
        "must",
        "of",
        "on",
        "or",
        "our",
        "shall",
        "should",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "which",
        "who",
        "with",
        "you",
    ]
)


def tokenize(text: str) -> list[str]:
    """Lowercase words, minus stopwords, with a trailing plural "s" removed."""
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]
    return [
        t[:-1] if len(t) > 3 and t.isalpha() and t.endswith("s") and not t.endswith("ss") else t
        for t in tokens
    ]


def bm25_scores(query: str, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Score each text against the query. Zero means no word in common."""
    documents = [Counter(tokenize(t)) for t in texts]
    lengths = [sum(d.values()) for d in documents]
    average = (sum(lengths) / len(lengths) if lengths else 0) or 1.0
    scores = [0.0] * len(texts)
    for term in set(tokenize(query)):
        containing = sum(1 for d in documents if term in d)
        if not containing:
            continue
        idf = math.log(1 + (len(texts) - containing + 0.5) / (containing + 0.5))
        for i, document in enumerate(documents):
            tf = document[term]
            scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lengths[i] / average))
    return scores


def fuse(rankings: list[list[int]], *, k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: combine rankings whose raw scores aren't comparable."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
