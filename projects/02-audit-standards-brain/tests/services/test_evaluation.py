"""The sample library's own questions, plus the scoring itself."""

from __future__ import annotations

import pytest

from auditbrain.core.config import Settings
from auditbrain.core.exceptions import CatalogError
from auditbrain.domain.models import Answer, Asker, CitedClaim, Hit
from auditbrain.services import evaluation
from auditbrain.services.evaluation import Question, evaluate, load_questions, rate
from auditbrain.services.index import ChunkIndex
from auditbrain.services.sync import load_index, sync
from tests.conftest import make_chunk


async def test_sample_questions_find_the_right_page_and_leak_nothing(settings: Settings) -> None:
    await sync(settings)
    questions = load_questions(settings.library)
    results = await evaluate(load_index(settings), questions, settings, with_answers=False)
    assert [r.question for r in results if r.right_page is False or r.leaked] == []


async def test_answers_are_scored_on_page_refusal_and_leaks(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    hit = Hit(make_chunk((2, "text")), 1.0)
    cited = Answer([CitedClaim("t", "q", "doc", 2, "c")], None, [hit])

    async def fake(index: ChunkIndex, question: str, asker: Asker, settings: Settings) -> Answer:
        return cited

    monkeypatch.setattr(evaluation, "answer", fake)
    right, wrong_page, should_refuse = await evaluate(
        ChunkIndex("none"),
        [
            Question(question="a", document="doc", page=2),
            Question(question="b", document="doc", page=3),
            Question(question="c", refuse=True, never_show=["doc"]),
        ],
        settings,
        with_answers=True,
    )
    assert (right.right_page, right.answered_right, right.leaked) == (True, True, False)
    assert (wrong_page.right_page, wrong_page.answered_right) == (False, False)
    assert (should_refuse.refused_right, should_refuse.leaked) == (False, True)


def test_a_question_needs_exactly_one_expectation(settings: Settings) -> None:
    path = settings.library / "questions.yaml"
    for bad in ("- {question: a}", "- {question: a, refuse: true, document: d, page: 1}", "3"):
        path.write_text(bad)
        with pytest.raises(CatalogError):
            load_questions(settings.library)


def test_rate_skips_checks_that_did_not_apply() -> None:
    assert rate([True, False, None]) == "1/2"
    assert rate([None]) == "not run"
