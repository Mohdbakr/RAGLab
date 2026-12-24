"""Command-line interface. The only place that reads settings and turns errors into exit codes."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import typer

from auditbrain.core.config import Settings, get_settings
from auditbrain.core.exceptions import AuditBrainError
from auditbrain.domain.models import Asker
from auditbrain.services import answering, evaluation, gaps, retrieval
from auditbrain.services import sync as syncing

app = typer.Typer(
    help="A second brain for audit standards: cites the page, or says it isn't there.",
    no_args_is_help=True,
)

_LIBRARY = typer.Option(None, help="Folder with catalog.yaml and the documents.")
_GROUPS = typer.Option(None, "--group", help="A group the asker is in. Repeat for more.")
_AS_OF = typer.Option(
    None, formats=["%Y-%m-%d"], help="Use the documents in force on this date, not today's."
)


def _settings(library: Path | None) -> Settings:
    settings = get_settings()
    return settings.model_copy(update={"library": library}) if library else settings


def _asker(groups: list[str] | None, as_of: datetime | None) -> Asker:
    return Asker(frozenset(groups or []), as_of.date() if as_of else None)


def _step(message: str) -> None:
    typer.echo(f"  -> {message}", err=True)


@contextmanager
def _clean_errors() -> Iterator[None]:
    try:
        yield
    except (AuditBrainError, OSError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(code=1) from e


@app.command()
def sync(library: Path | None = _LIBRARY) -> None:
    """Load new and changed documents, and drop removed or rejected ones."""
    with _clean_errors():
        report = asyncio.run(syncing.sync(_settings(library), on_step=_step))
    for doc_id, count in report.loaded.items():
        typer.echo(f"loaded       {doc_id} ({count} chunks)")
    for doc_id in report.unchanged:
        typer.echo(f"unchanged    {doc_id}")
    for doc_id in report.removed:
        typer.echo(f"removed      {doc_id}")
    for doc_id, hint in report.missing.items():
        typer.echo(f"missing      {doc_id}: {hint}")
    for name, problems in report.quarantined.items():
        typer.echo(f"quarantined  {name}: {'; '.join(problems)}")


@app.command()
def search(
    question: str,
    library: Path | None = _LIBRARY,
    group: list[str] | None = _GROUPS,
    as_of: datetime | None = _AS_OF,
) -> None:
    """Show the passages a question finds, without calling a chat model."""
    settings = _settings(library)
    with _clean_errors():
        index = syncing.load_index(settings)
        hits = asyncio.run(retrieval.retrieve(index, question, _asker(group, as_of), settings))
    if not hits:
        typer.echo("Nothing found.")
    for n, hit in enumerate(hits, start=1):
        typer.echo(f"[{n}] {hit.chunk.cite()} ({hit.chunk.authority})")
        typer.echo(f"    {' '.join(hit.chunk.text.split())[:160]}")


@app.command()
def ask(
    question: str,
    library: Path | None = _LIBRARY,
    group: list[str] | None = _GROUPS,
    as_of: datetime | None = _AS_OF,
) -> None:
    """Answer a question with a checked citation for every sentence, or refuse."""
    settings = _settings(library)
    with _clean_errors():
        index = syncing.load_index(settings)
        reply = asyncio.run(
            answering.answer(index, question, _asker(group, as_of), settings, on_step=_step)
        )
        if reply.refusal is not None:
            gap = gaps.record_gap(settings.library, question, reply)
            typer.echo("Not in the approved documents, so I won't guess.")
            typer.echo(f"Why: {reply.refusal}")
            typer.echo(f"Logged for: {gap.owner}")
            return
    for claim in reply.claims:
        typer.echo(f'{claim.text}\n    [{claim.citation}] "{claim.quote}"')


@app.command(name="gaps")
def show_gaps(library: Path | None = _LIBRARY) -> None:
    """List the questions the library couldn't answer, by document owner."""
    with _clean_errors():
        found = gaps.load_gaps(_settings(library).library)
    if not found:
        typer.echo("No unanswered questions.")
    for owner in sorted({g.owner for g in found}):
        typer.echo(owner)
        for gap in (g for g in found if g.owner == owner):
            typer.echo(f"  {gap.asked_at:%Y-%m-%d}  {gap.question}\n              {gap.reason}")


@app.command(name="eval")
def run_eval(
    library: Path | None = _LIBRARY,
    search_only: bool = typer.Option(False, help="Skip the chat model: score search alone."),
) -> None:
    """Score the library's questions.yaml. Exits with 1 if anything leaked."""
    settings = _settings(library)
    with _clean_errors():
        index = syncing.load_index(settings)
        questions = evaluation.load_questions(settings.library)
        results = asyncio.run(
            evaluation.evaluate(index, questions, settings, with_answers=not search_only)
        )
    for r in results:
        failed = r.leaked or False in (r.right_page, r.answered_right, r.refused_right)
        typer.echo(f"{'FAIL' if failed else 'ok  '}  {r.question}")
    typer.echo(f"\nright page found   {evaluation.rate([r.right_page for r in results])}")
    typer.echo(f"answered right     {evaluation.rate([r.answered_right for r in results])}")
    typer.echo(f"refused right      {evaluation.rate([r.refused_right for r in results])}")
    leaks = sum(r.leaked for r in results)
    typer.echo(f"leaks              {leaks}")
    if leaks:
        raise typer.Exit(code=1)


if __name__ == "__main__":  # pragma: no cover
    app()
