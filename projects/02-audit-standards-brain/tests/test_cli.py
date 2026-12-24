"""Tests for the command line, end to end over the sample library."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from auditbrain import cli
from auditbrain.core.config import Settings
from auditbrain.domain.models import Answer, CitedClaim
from auditbrain.services import answering

runner = CliRunner()


@pytest.fixture(autouse=True)
def use_sample(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "get_settings", lambda: settings)


def run(*args: str) -> tuple[int, str]:
    result = runner.invoke(cli.app, args)
    return result.exit_code, result.output


def test_search_before_sync_explains_itself() -> None:
    code, output = run("search", "anything")
    assert code == 1
    assert "auditbrain sync" in output


def test_sync_search_and_eval() -> None:
    assert run("sync")[0] == 0
    assert "2.1, p.2 (mandatory)" in run("search", "weekly sample size")[1]
    assert run("search", "zebra")[1].strip() == "Nothing found."
    code, output = run("eval", "--search-only")
    assert code == 0
    assert "FAIL" not in output


def test_group_and_date_change_what_is_found() -> None:
    run("sync")
    assert "Escalation" not in run("search", "suspects fraud")[1]
    assert "Escalation" in run("search", "suspects fraud", "--group", "audit-leadership")[1]
    assert "Edition 1" in run("search", "retention years", "--as-of", "2024-06-30")[1]


def test_eval_fails_when_something_leaks(settings: Settings) -> None:
    run("sync")
    (settings.library / "questions.yaml").write_text(
        "- {question: retention, refuse: true, never_show: [audit-manual-2026]}"
    )
    assert run("eval", "--search-only")[0] == 1


def test_a_refusal_is_logged_for_the_document_owner() -> None:
    run("sync")
    assert "No unanswered questions" in run("gaps")[1]
    assert "won't guess" in run("ask", "zebra")[1]  # matches nothing, so no model is called
    code, output = run("gaps")
    assert code == 0
    assert "Unassigned" in output
    assert "zebra" in output


def test_an_answer_prints_its_quote_and_citation(monkeypatch: pytest.MonkeyPatch) -> None:
    run("sync")

    async def fake(*_: object, **__: object) -> Answer:
        return Answer(
            [CitedClaim("Keep seven years.", "seven years", "d", 3, "Manual, p.3")], None, []
        )

    monkeypatch.setattr(answering, "answer", fake)
    output = run("ask", "how long?")[1]
    assert "Keep seven years." in output
    assert '[Manual, p.3] "seven years"' in output
