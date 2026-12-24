"""Tests for the answer path, with scripted model replies."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import BaseModel

from auditbrain.core.config import Settings
from auditbrain.domain.models import Answer, Asker
from auditbrain.services import answering
from auditbrain.services.answering import (
    Draft,
    DraftClaim,
    Ruling,
    Verdict,
    Verdicts,
    answer,
    find_quote,
)
from auditbrain.services.index import ChunkIndex
from tests.conftest import make_chunk

CHUNK = make_chunk(
    (4, "3.18 Auditors must be independent from"),
    (5, "the audited entity, both in mind and in appearance."),
)
GOOD = Draft(
    claims=[
        DraftClaim(
            text="Auditors must be independent in mind and appearance.",
            passage=1,
            quote="both in mind and in appearance",
        )
    ]
)
INVENTED = Draft(claims=[DraftClaim(text="x", passage=1, quote="auditors may skip this step")])
YES = Ruling(enough=True, reason="on point")
PASS = Verdicts(verdicts=[Verdict(supported=True, reason="")])
FAIL = Verdicts(verdicts=[Verdict(supported=False, reason="drops a condition")])

type Run = Callable[..., tuple[ChunkIndex, list[str]]]


class TestFindQuote:
    def test_finds_the_page_even_across_a_page_break(self) -> None:
        assert find_quote(CHUNK, "must be independent from the audited entity") == 4
        assert find_quote(CHUNK, "“Both in mind and in appearance.”") == 5

    @pytest.mark.parametrize(
        "quote",
        [
            "must not be independent from",
            "should be independent from the",
            "both in mind and appearance",
            "independent",  # too short to prove anything
            "",
        ],
    )
    def test_rejects_changed_or_trivial_quotes(self, quote: str) -> None:
        assert find_quote(CHUNK, quote) is None

    def test_matches_whole_words_only(self) -> None:
        assert find_quote(make_chunk((1, "we are unable to do it")), "able to do it") is None


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Run:
    def run(*replies: BaseModel) -> tuple[ChunkIndex, list[str]]:
        queue = list(replies)
        prompts: list[str] = []

        async def fake(system: str, user: str, *, model: str, reply: type[BaseModel]) -> BaseModel:
            prompts.append(user)
            result = queue.pop(0)
            assert isinstance(result, reply)
            return result

        monkeypatch.setattr(answering, "ask_model", fake)
        index = ChunkIndex("none")
        index.replace_document("doc", "f", [CHUNK], [[]])
        return index, prompts

    return run


async def ask(index: ChunkIndex, settings: Settings, question: str = "independent?") -> Answer:
    return await answer(index, question, Asker(), settings)


async def test_a_supported_answer_cites_the_quoted_page(script: Run, settings: Settings) -> None:
    index, _ = script(YES, GOOD, PASS)
    result = await ask(index, settings)
    assert result.refusal is None
    assert result.claims[0].page == 5
    assert result.claims[0].citation == "Manual, v1, 3.18, p.5"


async def test_no_matching_passage_refuses_without_calling_a_model(
    script: Run, settings: Settings
) -> None:
    index, prompts = script()
    assert (await ask(index, settings, "zebra")).refusal
    assert prompts == []


async def test_thin_evidence_is_refused_before_drafting(script: Run, settings: Settings) -> None:
    index, prompts = script(Ruling(enough=False, reason="no limit is given"))
    result = await ask(index, settings)
    assert result.refusal == "no limit is given"
    assert len(prompts) == 1


async def test_an_invented_quote_never_reaches_the_judge_and_gets_one_retry(
    script: Run, settings: Settings
) -> None:
    index, prompts = script(YES, INVENTED, GOOD, PASS)
    assert (await ask(index, settings)).refusal is None
    assert "isn't in passage 1" in prompts[2]


@pytest.mark.parametrize(
    "replies",
    [
        (YES, INVENTED, INVENTED),
        (YES, GOOD, FAIL, GOOD, FAIL),
        (YES, Draft(claims=[]), Draft(claims=[])),
        (YES, GOOD, Verdicts(verdicts=[]), GOOD, Verdicts(verdicts=[])),
        (YES, *[Draft(claims=[DraftClaim(text="x", passage=9, quote="a b c d")])] * 2),
    ],
)
async def test_two_failed_drafts_become_a_refusal(
    script: Run, settings: Settings, replies: tuple[BaseModel, ...]
) -> None:
    index, _ = script(*replies)
    result = await ask(index, settings)
    assert result.claims == []
    assert result.refusal is not None
