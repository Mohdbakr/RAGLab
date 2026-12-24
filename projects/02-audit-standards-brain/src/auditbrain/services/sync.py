"""Bring the index in line with the library: new and changed in, removed and rejected out."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from auditbrain.core.config import Settings
from auditbrain.core.exceptions import IndexStoreError, ReadError
from auditbrain.domain.chunking import chunk_sections, split_sections
from auditbrain.domain.labels import LabelRules, check_label
from auditbrain.domain.models import Chunk, DocumentLabel
from auditbrain.services.index import NO_EMBEDDINGS, ChunkIndex
from auditbrain.services.library import load_catalog, load_rules, read_document
from auditbrain.services.providers import embed

# Raise this when reading or chunking changes, so existing indexes rebuild.
_LOADER_VERSION = 1


@dataclass
class SyncReport:
    """What a sync did, by document id."""

    loaded: dict[str, int] = field(default_factory=dict)  # id -> chunks
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    missing: dict[str, str] = field(default_factory=dict)  # id -> where to get it
    quarantined: dict[str, list[str]] = field(default_factory=dict)  # id or file -> problems


def index_path(library: Path) -> Path:
    """Where a library's index lives."""
    return library / ".index.npz"


def _fingerprint(
    content: bytes, label: DocumentLabel, rules: LabelRules, settings: Settings
) -> str:
    """Hash everything a document's chunks depend on, so any change reloads it."""
    digest = hashlib.sha256(content)
    for part in (
        label.model_dump_json(),
        *(level.model_dump_json() for level in rules.structures[label.structure]),
        f"{settings.max_words}/{settings.min_words}/{settings.overlap_words}/{_LOADER_VERSION}",
    ):
        digest.update(b"\0" + part.encode())
    return digest.hexdigest()


def build_chunks(
    path: Path, label: DocumentLabel, rules: LabelRules, settings: Settings
) -> list[Chunk]:
    """Read one document and cut it into labelled chunks."""
    sections = split_sections(read_document(path), rules.structures[label.structure])
    if not any(s.path for s in sections):
        raise ReadError(
            f"{path.name}: no headings match the {label.structure!r} structure, "
            "so it can't be cut or cited properly"
        )
    return chunk_sections(
        sections,
        label,
        max_words=settings.max_words,
        min_words=settings.min_words,
        overlap_words=settings.overlap_words,
    )


async def sync(
    settings: Settings, *, on_step: Callable[[str], None] = lambda _: None
) -> SyncReport:
    """Load what's new or changed and drop what's gone, replaced or no longer allowed.

    Saves after each document, so an interrupted first load resumes where it stopped.
    A document that fails its label check is removed if it was loaded before: its
    old labels, including who may open it, can no longer be trusted.
    """
    library = settings.library
    rules = load_rules(settings.rules)
    entries = load_catalog(library)
    path = index_path(library)
    report = SyncReport()

    index = ChunkIndex(settings.embedding_model)
    if path.exists():
        existing = ChunkIndex.load(path)
        if existing.embedding_model == settings.embedding_model:
            index = existing
        else:
            on_step(f"embedding model changed from {existing.embedding_model}: rebuilding")

    ready: list[tuple[DocumentLabel, Path, str]] = []
    for entry in entries:
        label, problems = check_label(entry, rules)
        if label is None:
            report.quarantined[str(entry.get("id") or entry.get("file"))] = problems
            continue
        file = library / label.file
        if not file.is_file():
            report.missing[label.id] = f"save it as {file}" + (
                f", from {label.source_url}" if label.source_url else ""
            )
            continue
        ready.append((label, file, _fingerprint(file.read_bytes(), label, rules, settings)))

    known_files = {str(e.get("file")) for e in entries}
    for file in sorted(library.iterdir()):
        if file.suffix.lower() in {".pdf", ".md", ".txt"} and file.name not in known_files:
            report.quarantined[file.name] = ["not in catalog.yaml, so it has no labels"]

    # Drop what may no longer be shown before the slow part, not after it.
    # A changed label counts: the old one may let in people the new one keeps out.
    labels = {label.id: label for label, _, _ in ready}
    stale = {c.label.id for c in index.chunks if c.label != labels.get(c.label.id)}
    for doc_id in [d for d in index.fingerprints if d in stale or d not in labels]:
        index.remove_document(doc_id)
        if doc_id not in labels:
            report.removed.append(doc_id)
    index.save(path)

    for label, file, fingerprint in ready:
        if index.fingerprints.get(label.id) == fingerprint:
            report.unchanged.append(label.id)
            continue
        try:
            chunks = build_chunks(file, label, rules, settings)
        except ReadError as e:
            report.quarantined[label.id] = [str(e)]
            index.remove_document(label.id)
            index.save(path)
            continue
        on_step(f"{label.id}: cut into {len(chunks)} chunks")
        vectors: list[list[float]] = [[] for _ in chunks]
        if settings.embedding_model != NO_EMBEDDINGS:
            vectors = await embed([c.search_text for c in chunks], model=settings.embedding_model)
        index.replace_document(label.id, fingerprint, chunks, vectors)
        index.save(path)
        report.loaded[label.id] = len(chunks)
    return report


def load_index(settings: Settings) -> ChunkIndex:
    """Load a library's index, checking it was built with the current embedding model."""
    index = ChunkIndex.load(index_path(settings.library))
    if index.embedding_model != settings.embedding_model:
        raise IndexStoreError(
            f"The index was built with {index.embedding_model!r}, but the settings say "
            f"{settings.embedding_model!r}. Run `auditbrain sync` to rebuild it."
        )
    return index
