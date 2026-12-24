"""Every network call: embeddings, reranking and structured chat, all through litellm."""

from __future__ import annotations

import litellm
from pydantic import BaseModel, ValidationError

from auditbrain.core.exceptions import ProviderError

_BATCH = 64


async def embed(texts: list[str], *, model: str) -> list[list[float]]:
    """Embed texts, in order."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), _BATCH):
        batch = texts[start : start + _BATCH]
        try:
            response = await litellm.aembedding(model=model, input=batch)
            vectors += [item["embedding"] for item in response.data]
        except Exception as e:
            raise ProviderError(f"Embedding with {model!r} failed: {e}") from e
    return vectors


async def rerank(
    query: str, texts: list[str], *, model: str, top_n: int
) -> list[tuple[int, float]]:
    """Read each text against the query and return the best ``(position, score)`` pairs."""
    try:
        response = await litellm.arerank(model=model, query=query, documents=texts, top_n=top_n)
        return [(r["index"], float(r["relevance_score"])) for r in response.results or []]
    except Exception as e:
        raise ProviderError(f"Reranking with {model!r} failed: {e}") from e


async def ask_model[T: BaseModel](system: str, user: str, *, model: str, reply: type[T]) -> T:
    """Ask a chat model for a reply in the given shape."""
    try:
        response = await litellm.acompletion(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format=reply,
        )
        content = response.choices[0].message.content or ""
    except Exception as e:
        raise ProviderError(f"The call to {model!r} failed: {e}") from e
    try:
        return reply.model_validate_json(content)
    except ValidationError as e:
        raise ProviderError(f"{model!r} did not return a valid {reply.__name__}: {e}") from e
