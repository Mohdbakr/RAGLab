"""Score the system on questions with known answers. Run it after every change."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from auditbrain.core.config import Settings
from auditbrain.core.exceptions import CatalogError
from auditbrain.domain.models import Asker, Chunk
from auditbrain.services.answering import answer
from auditbrain.services.index import ChunkIndex
from auditbrain.services.library import load_yaml
from auditbrain.services.retrieval import retrieve


class Question(BaseModel):
    """A test question: either where its answer is, or that it must be refused.

    ``never_show`` names documents that must not be retrieved for this asker.
    """

    model_config = ConfigDict(extra="forbid")

    question: str
    document: str | None = None
    page: int | None = None
    refuse: bool = False
    never_show: list[str] = []
    groups: list[str] = []
    as_of: date | None = None

    @model_validator(mode="after")
    def _answer_or_refuse(self) -> Question:
        if self.refuse == (self.document is not None and self.page is not None):
            raise ValueError("give either 'document' and 'page', or 'refuse: true'")
        return self


@dataclass(frozen=True)
class Result:
    """How one question went. ``None`` means the check didn't apply."""

    question: str
    right_page: bool | None  # the page holding the answer was retrieved
    leaked: bool  # a never_show document was retrieved
    answered_right: bool | None = None  # answered, citing the right page
    refused_right: bool | None = None  # refused a question it should refuse


def load_questions(library: Path) -> list[Question]:
    """Load a library's question set."""
    path = library / "questions.yaml"
    try:
        return [Question.model_validate(q) for q in load_yaml(path) or []]
    except (ValidationError, TypeError) as e:
        raise CatalogError(f"Invalid question set in {path}: {e}") from e


async def evaluate(
    index: ChunkIndex, questions: list[Question], settings: Settings, *, with_answers: bool
) -> list[Result]:
    """Run every question through search, and through the full answer path if asked to."""
    results = []
    for q in questions:
        asker = Asker(frozenset(q.groups), q.as_of)
        reply = await answer(index, q.question, asker, settings) if with_answers else None
        hits = reply.hits if reply else await retrieve(index, q.question, asker, settings)
        results.append(
            Result(
                question=q.question,
                right_page=None if q.refuse else any(_has_page(h.chunk, q) for h in hits),
                leaked=any(h.chunk.label.id in q.never_show for h in hits),
                answered_right=None
                if q.refuse or reply is None
                else any(c.document == q.document and c.page == q.page for c in reply.claims),
                refused_right=None if not q.refuse or reply is None else reply.refusal is not None,
            )
        )
    return results


def _has_page(chunk: Chunk, q: Question) -> bool:
    return chunk.label.id == q.document and any(page == q.page for page, _ in chunk.lines)


def rate(outcomes: list[bool | None]) -> str:
    """Format a pass rate, skipping checks that didn't apply."""
    applied = [o for o in outcomes if o is not None]
    return f"{sum(applied)}/{len(applied)}" if applied else "not run"
