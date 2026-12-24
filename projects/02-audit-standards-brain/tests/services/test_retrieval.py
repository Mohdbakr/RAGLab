"""Tests for retrieval: the filter comes first, then both searches, then the reranker."""

from __future__ import annotations

import pytest

from auditbrain.core.config import Settings
from auditbrain.domain.models import Asker
from auditbrain.services import retrieval
from auditbrain.services.index import ChunkIndex
from auditbrain.services.retrieval import retrieve
from tests.conftest import make_chunk


def make_index(model: str = "none") -> ChunkIndex:
    index = ChunkIndex(model)
    index.replace_document("open", "f", [make_chunk((1, "apples and pears"), id="open")], [[1, 0]])
    index.replace_document("other", "f", [make_chunk((1, "bread"), id="other")], [[0, 1]])
    index.replace_document(
        "secret", "f", [make_chunk((1, "apples fraud"), id="secret", access=["audit"])], [[1, 0]]
    )
    return index


async def ids(index: ChunkIndex, question: str, asker: Asker, settings: Settings) -> list[str]:
    return [h.chunk.label.id for h in await retrieve(index, question, asker, settings)]


async def test_restricted_chunks_need_the_group(settings: Settings) -> None:
    index = make_index()
    assert await ids(index, "apples", Asker(), settings) == ["open"]
    assert set(await ids(index, "apples", Asker(frozenset({"audit"})), settings)) == {
        "open",
        "secret",
    }


async def test_meaning_finds_what_exact_words_miss(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake(texts: list[str], *, model: str) -> list[list[float]]:
        return [[0.0, 1.0]]

    monkeypatch.setattr(retrieval, "embed", fake)
    fake_model = settings.model_copy(update={"embedding_model": "fake"})
    assert await ids(make_index(), "loaf", Asker(), settings) == []
    assert (await ids(make_index("fake"), "loaf", Asker(), fake_model))[0] == "other"


async def test_the_reranker_sees_only_visible_text_and_sets_the_order(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    async def fake(
        query: str, texts: list[str], *, model: str, top_n: int
    ) -> list[tuple[int, float]]:
        seen.extend(texts)
        return [(1, 0.9), (0, 0.1)]

    monkeypatch.setattr(retrieval, "rerank", fake)
    reranking = settings.model_copy(update={"rerank_model": "fake"})
    assert await ids(make_index(), "apples bread", Asker(), settings) == ["other", "open"]
    assert await ids(make_index(), "apples bread", Asker(), reranking) == ["open", "other"]
    assert not any("fraud" in text for text in seen)
