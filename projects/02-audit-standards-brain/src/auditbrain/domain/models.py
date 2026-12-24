"""Shared data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict

Authority = Literal["mandatory", "guidance", "unspecified"]

EVERYONE = "everyone"


@dataclass(frozen=True)
class Block:
    """A line of text, or a whole table, and the page it's on."""

    text: str
    page: int


@dataclass
class Section:
    """The blocks under one heading."""

    path: tuple[str, ...]
    refs: list[str]
    authority: Authority
    blocks: list[Block] = field(default_factory=list)


class DocumentLabel(BaseModel):
    """One catalog entry: what a document is, whether it applies, and who may open it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    version: str
    file: str
    framework: str
    doc_type: str
    status: str
    rights: str
    access: list[str]
    owner: str
    structure: str
    effective_from: date
    effective_to: date | None = None
    source_url: str | None = None


class Chunk(BaseModel):
    """One searchable passage, carrying its document's full label.

    Attributes:
        lines: ``(page, text)`` pairs, so a quote can be traced to its exact page.
        refs: Standard or section numbers the passage covers, e.g. ``["9.1"]``.
    """

    label: DocumentLabel
    path: list[str]
    refs: list[str]
    authority: Authority
    lines: list[tuple[int, str]]

    @property
    def text(self) -> str:
        """The passage as it appears in the document."""
        return "\n".join(text for _, text in self.lines)

    @property
    def search_text(self) -> str:
        """The passage with its breadcrumb, so it still makes sense out of context."""
        return " > ".join([self.label.title, *self.path]) + "\n" + self.text

    def cite(self, page: int | None = None) -> str:
        """Render a citation, to one page if known and the passage's range if not."""
        first, last = self.lines[0][0], self.lines[-1][0]
        if page is not None:
            where = f"p.{page}"
        else:
            where = f"p.{first}" if first == last else f"p.{first}-{last}"
        parts = [f"{self.label.title}, {self.label.version}"]
        if self.refs:
            parts.append(self.refs[0] if len(self.refs) == 1 else f"{self.refs[0]}-{self.refs[-1]}")
        elif self.path:
            parts.append(self.path[0])
        return ", ".join([*parts, where])


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk and its score. Scores only rank hits within one search."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Asker:
    """Who is asking, and for which date."""

    groups: frozenset[str] = frozenset()
    as_of: date | None = None

    def may_see(self, label: DocumentLabel) -> bool:
        """Whether a document may be searched for this person and date.

        With no date, only current documents already in force count. With one,
        whatever is in force that day counts, even if since replaced or still to come.
        """
        if not (self.groups | {EVERYONE}) & set(label.access):
            return False
        if self.as_of is None and label.status != "current":
            return False
        day = self.as_of or date.today()
        return (
            label.status != "draft"
            and label.effective_from <= day
            and (label.effective_to is None or day <= label.effective_to)
        )


@dataclass(frozen=True)
class CitedClaim:
    """One sentence of an answer, with the verbatim quote that proves it."""

    text: str
    quote: str
    document: str
    page: int
    citation: str


@dataclass(frozen=True)
class Answer:
    """A checked answer, or a refusal with its reason.

    ``claims`` is empty exactly when the question was refused.
    """

    claims: list[CitedClaim]
    refusal: str | None
    hits: list[Hit]
