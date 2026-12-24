"""Tests for sync and the index: what goes in, what comes out, and when."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from auditbrain.core.config import Settings
from auditbrain.core.exceptions import IndexStoreError, ProviderError
from auditbrain.services import sync as syncing
from auditbrain.services.index import ChunkIndex
from auditbrain.services.sync import index_path, load_index, sync


def edit_entry(settings: Settings, doc_id: str, **changes: Any) -> None:
    path = settings.library / "catalog.yaml"
    data = yaml.safe_load(path.read_text())
    next(e for e in data["documents"] if e["id"] == doc_id).update(changes)
    path.write_text(yaml.safe_dump(data))


def loaded_ids(settings: Settings) -> set[str]:
    return {c.label.id for c in load_index(settings).chunks}


async def test_second_sync_changes_nothing(settings: Settings) -> None:
    first = await sync(settings)
    second = await sync(settings)
    assert set(first.loaded) == set(second.unchanged)
    assert len(first.loaded) == 3
    assert not second.loaded


async def test_only_the_edited_document_is_reloaded(settings: Settings) -> None:
    await sync(settings)
    path = settings.library / "escalation-policy.md"
    path.write_text(path.read_text().replace("24 hours", "12 hours"))

    report = await sync(settings)

    assert list(report.loaded) == ["escalation-policy"]
    text = " ".join(c.text for c in load_index(settings).chunks)
    assert "12 hours" in text
    assert "24 hours" not in text


async def test_a_label_change_alone_reaches_the_index(settings: Settings) -> None:
    await sync(settings)
    edit_entry(settings, "audit-manual-2026", access=["audit-leadership"])
    assert list((await sync(settings)).loaded) == ["audit-manual-2026"]


async def test_deleted_files_leave_the_index(settings: Settings) -> None:
    await sync(settings)
    (settings.library / "escalation-policy.md").unlink()
    report = await sync(settings)
    assert report.removed == ["escalation-policy"]
    assert "escalation-policy" in report.missing
    assert "escalation-policy" not in loaded_ids(settings)


async def test_a_document_that_fails_its_label_check_is_pulled(settings: Settings) -> None:
    await sync(settings)
    edit_entry(settings, "audit-manual-2026", rights="license-needed")
    report = await sync(settings)
    assert "audit-manual-2026" in report.quarantined
    assert "audit-manual-2026" not in loaded_ids(settings)


async def test_unlabelled_and_unstructured_files_are_quarantined(settings: Settings) -> None:
    (settings.library / "stray.md").write_text("# Hello\nText")
    (settings.library / "escalation-policy.md").write_text("No headings at all.")
    report = await sync(settings)
    assert set(report.quarantined) == {"stray.md", "escalation-policy"}
    assert "escalation-policy" not in loaded_ids(settings)


async def test_a_provider_failure_keeps_finished_documents_and_drops_restricted_ones(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = settings.model_copy(update={"embedding_model": "fake"})
    calls = 0

    async def flaky(texts: list[str], *, model: str) -> list[list[float]]:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ProviderError("down")
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(syncing, "embed", flaky)
    with pytest.raises(ProviderError):
        await sync(settings)
    assert loaded_ids(settings) == {"audit-manual-2026"}

    report = await sync(settings)
    assert report.unchanged == ["audit-manual-2026"]
    assert len(report.loaded) == 2


async def test_a_tightened_label_applies_even_if_reloading_fails(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = settings.model_copy(update={"embedding_model": "fake"})

    async def works(texts: list[str], *, model: str) -> list[list[float]]:
        return [[1.0] for _ in texts]

    async def down(texts: list[str], *, model: str) -> list[list[float]]:
        raise ProviderError("down")

    monkeypatch.setattr(syncing, "embed", works)
    await sync(settings)
    edit_entry(settings, "audit-manual-2026", access=["audit-leadership"])
    monkeypatch.setattr(syncing, "embed", down)
    with pytest.raises(ProviderError):
        await sync(settings)
    assert loaded_ids(settings) == {"audit-manual-2023", "escalation-policy"}


async def test_changing_the_embedding_model_rebuilds(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    await sync(settings)
    changed = settings.model_copy(update={"embedding_model": "fake"})
    with pytest.raises(IndexStoreError, match="sync"):
        load_index(changed)

    async def fake(texts: list[str], *, model: str) -> list[list[float]]:
        return [[1.0, 2.0] for _ in texts]

    monkeypatch.setattr(syncing, "embed", fake)
    assert len((await sync(changed)).loaded) == 3
    index = load_index(changed)
    assert index.vectors.shape == (len(index.chunks), 2)


def test_missing_and_damaged_indexes_say_what_to_do(tmp_path: Path) -> None:
    path = index_path(tmp_path)
    with pytest.raises(IndexStoreError, match="sync"):
        ChunkIndex.load(path)
    path.write_bytes(b"junk")
    with pytest.raises(IndexStoreError, match="Delete it"):
        ChunkIndex.load(path)
