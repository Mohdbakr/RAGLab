"""Tests for label checks: anything off the approved lists is rejected."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from auditbrain.domain.labels import LabelRules, check_label
from auditbrain.domain.models import Asker
from tests.conftest import make_entry, make_label


def test_a_valid_entry_has_no_problems(rules: LabelRules) -> None:
    label, problems = check_label(make_entry(), rules)
    assert label is not None
    assert problems == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"framework": "COSO-ish"}, "framework"),
        ({"access": ["everyone", "typo"]}, "access"),
        ({"access": []}, "access"),
        ({"structure": "unknown"}, "structure"),
        ({"rights": "unconfirmed"}, "confirmed"),
        ({"status": "replaced"}, "effective_to"),
        ({"effective_from": "soon"}, "effective_from"),
        ({"surprise": 1}, "surprise"),
    ],
)
def test_a_bad_label_is_rejected_and_named(
    rules: LabelRules, change: dict[str, Any], expected: str
) -> None:
    label, problems = check_label(make_entry(**change), rules)
    assert label is None
    assert expected in " ".join(problems)


class TestMaySee:
    def test_group_membership_is_required(self) -> None:
        label = make_label(access=["audit"])
        assert not Asker().may_see(label)
        assert not Asker(frozenset({"hr"})).may_see(label)
        assert Asker(frozenset({"audit"})).may_see(label)

    @pytest.mark.parametrize("status", ["replaced", "draft"])
    def test_without_a_date_only_current_documents_count(self, status: str) -> None:
        assert not Asker().may_see(make_label(status=status, effective_to=date(2025, 12, 31)))

    def test_a_document_not_yet_in_force_needs_a_later_date(self) -> None:
        start = date.today() + timedelta(days=1)
        upcoming = make_label(effective_from=start)
        assert not Asker().may_see(upcoming)
        assert Asker(as_of=start).may_see(upcoming)

    def test_a_date_selects_what_was_in_force_including_both_end_days(self) -> None:
        old = make_label(status="replaced", effective_to=date(2025, 12, 31))
        assert Asker(as_of=date(2025, 1, 1)).may_see(old)
        assert Asker(as_of=date(2025, 12, 31)).may_see(old)
        assert not Asker(as_of=date(2024, 12, 31)).may_see(old)
        assert not Asker(as_of=date(2026, 1, 1)).may_see(old)

    def test_a_date_never_reveals_drafts_or_restricted_documents(self) -> None:
        day = date(2025, 6, 1)
        assert not Asker(as_of=day).may_see(make_label(status="draft"))
        assert not Asker(as_of=day).may_see(make_label(access=["audit"]))
