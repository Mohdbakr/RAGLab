"""Tests for exact-word scoring and rank fusion."""

from __future__ import annotations

from auditbrain.domain.search import bm25_scores, fuse, tokenize


def test_identifiers_stay_whole() -> None:
    assert tokenize("See 3.18, GAO-24-106786 and IA-204.") == [
        "see",
        "3.18",
        "gao-24-106786",
        "ia-204",
    ]


def test_an_exact_number_beats_near_misses() -> None:
    scores = bm25_scores("What does 3.18 say?", ["3.17 text", "3.18 text", "3.19 text"])
    assert scores[1] > 0
    assert scores[0] == scores[2] == 0


def test_rare_words_count_more_than_common_ones() -> None:
    texts = ["audit independence", "audit plan", "audit report"]
    scores = bm25_scores("audit independence", texts)
    assert scores[0] > scores[1] > 0


def test_nothing_to_search_or_ask() -> None:
    assert bm25_scores("audit", []) == []
    assert bm25_scores("the of", ["audit"]) == [0.0]


def test_fusion_prefers_items_both_rankings_like() -> None:
    assert [item for item, _ in fuse([[1, 2, 3], [4, 2, 5]])][0] == 2
