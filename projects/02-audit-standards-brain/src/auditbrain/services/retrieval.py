"""The evidence room: filter by who's asking, search twice, fuse, and optionally rerank."""

from __future__ import annotations

import numpy as np

from auditbrain.core.config import Settings
from auditbrain.domain.models import Asker, Hit
from auditbrain.domain.search import bm25_scores, fuse
from auditbrain.services.index import NO_EMBEDDINGS, ChunkIndex
from auditbrain.services.providers import embed, rerank


async def retrieve(index: ChunkIndex, question: str, asker: Asker, settings: Settings) -> list[Hit]:
    """Find the passages most likely to answer a question.

    Access, status and date are applied before either search runs, so a
    passage the asker may not see never reaches a ranking, a prompt or a log.
    """
    visible = index.visible_to(asker)
    if not visible:
        return []
    texts = [index.chunks[i].search_text for i in visible]

    words = bm25_scores(question, texts)
    by_words = sorted((i for i, s in enumerate(words) if s > 0), key=lambda i: -words[i])
    rankings = [by_words[: settings.candidates]]

    if settings.embedding_model != NO_EMBEDDINGS:
        (vector,) = await embed([question], model=settings.embedding_model)
        query = np.array(vector, dtype=np.float32)
        matrix = index.vectors[visible]
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
        similarity = (matrix @ query) / (norms + 1e-10)
        rankings.append([int(i) for i in np.argsort(-similarity)[: settings.candidates]])

    ranked = fuse(rankings)[: settings.candidates]
    if settings.rerank_model and ranked:
        order = await rerank(
            question,
            [texts[i] for i, _ in ranked],
            model=settings.rerank_model,
            top_n=settings.top_k,
        )
        ranked = [(ranked[position][0], score) for position, score in order]
    return [Hit(index.chunks[visible[i]], score) for i, score in ranked[: settings.top_k]]
