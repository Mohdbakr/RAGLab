"""A log of questions the library couldn't answer, so someone can fill the gap."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from auditbrain.domain.models import Answer


class Gap(BaseModel):
    """One unanswered question. ``owner`` looks after the closest document found, if any."""

    asked_at: datetime
    question: str
    reason: str
    owner: str


def gaps_path(library: Path) -> Path:
    """Where a library's gap log lives."""
    return library / ".gaps.jsonl"


def record_gap(library: Path, question: str, answer: Answer) -> Gap:
    """Append a refused question to the log."""
    gap = Gap(
        asked_at=datetime.now(UTC),
        question=question,
        reason=answer.refusal or "",
        owner=answer.hits[0].chunk.label.owner if answer.hits else "Unassigned",
    )
    with gaps_path(library).open("a", encoding="utf-8") as f:
        f.write(gap.model_dump_json() + "\n")
    return gap


def load_gaps(library: Path) -> list[Gap]:
    """Read the log, oldest first."""
    path = gaps_path(library)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Gap.model_validate(json.loads(line)) for line in lines if line]
