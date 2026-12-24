"""Shared fixtures. No test touches the network."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from auditbrain.core.config import Settings
from auditbrain.domain.labels import LabelRules
from auditbrain.domain.models import Authority, Chunk, DocumentLabel
from auditbrain.services.library import load_rules

PROJECT = Path(__file__).parent.parent


@pytest.fixture
def rules() -> LabelRules:
    """The rules this project ships."""
    return load_rules(PROJECT / "label_rules.yaml")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Keyless settings over a private copy of the sample library."""
    library = tmp_path / "sample"
    shutil.copytree(PROJECT / "sample", library, ignore=shutil.ignore_patterns(".*"))
    return Settings(
        _env_file=None,
        library=library,
        rules=PROJECT / "label_rules.yaml",
        embedding_model="none",
        rerank_model="",
    )


def make_entry(**changes: Any) -> dict[str, Any]:
    """A valid catalog entry."""
    entry: dict[str, Any] = {
        "id": "doc",
        "title": "Manual",
        "version": "v1",
        "file": "doc.md",
        "framework": "INTERNAL",
        "doc_type": "manual",
        "status": "current",
        "rights": "own-content",
        "access": ["everyone"],
        "owner": "Methodology",
        "structure": "markdown",
        "effective_from": date(2025, 1, 1),
    }
    return entry | changes


def make_label(**changes: Any) -> DocumentLabel:
    """A valid document label."""
    return DocumentLabel.model_validate(make_entry(**changes))


def make_chunk(*lines: tuple[int, str], authority: Authority = "mandatory", **label: Any) -> Chunk:
    """A chunk with the given ``(page, text)`` lines."""
    return Chunk(
        label=make_label(**label),
        path=["Section"],
        refs=["3.18"],
        authority=authority,
        lines=list(lines),
    )
