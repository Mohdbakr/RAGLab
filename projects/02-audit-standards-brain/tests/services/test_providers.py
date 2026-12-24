"""Tests for the litellm calls, with litellm itself faked."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import litellm
import pytest

from auditbrain.core.exceptions import ProviderError
from auditbrain.services.answering import Ruling
from auditbrain.services.providers import ask_model, embed, rerank


async def test_embed_batches_and_keeps_order(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []

    async def fake(*, model: str, input: list[str]) -> Any:
        sizes.append(len(input))
        return SimpleNamespace(data=[{"embedding": [float(t)]} for t in input])

    monkeypatch.setattr(litellm, "aembedding", fake)
    assert await embed([str(n) for n in range(150)], model="m") == [[float(n)] for n in range(150)]
    assert sizes == [64, 64, 22]


async def test_rerank_returns_positions_and_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake(**_: Any) -> Any:
        return SimpleNamespace(results=[{"index": 1, "relevance_score": 0.5}])

    monkeypatch.setattr(litellm, "arerank", fake)
    assert await rerank("q", ["a", "b"], model="m", top_n=1) == [(1, 0.5)]


@pytest.mark.parametrize("content", ["not json", "{}", None])
async def test_a_malformed_reply_is_a_provider_error(
    monkeypatch: pytest.MonkeyPatch, content: str | None
) -> None:
    async def fake(**_: Any) -> Any:
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr(litellm, "acompletion", fake)
    with pytest.raises(ProviderError, match="Ruling"):
        await ask_model("s", "u", model="m", reply=Ruling)


async def test_provider_failures_are_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    async def down(**_: Any) -> Any:
        raise RuntimeError("down")

    for name in ("aembedding", "arerank", "acompletion"):
        monkeypatch.setattr(litellm, name, down)
    with pytest.raises(ProviderError, match="down"):
        await embed(["a"], model="m")
    with pytest.raises(ProviderError, match="down"):
        await rerank("q", ["a"], model="m", top_n=1)
    with pytest.raises(ProviderError, match="down"):
        await ask_model("s", "u", model="m", reply=Ruling)
