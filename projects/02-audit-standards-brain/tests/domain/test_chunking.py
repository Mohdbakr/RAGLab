"""Tests for heading-based chunking, using the structures this project ships."""

from __future__ import annotations

from auditbrain.domain.chunking import chunk_sections, split_sections
from auditbrain.domain.labels import LabelRules
from auditbrain.domain.models import Block, Chunk
from tests.conftest import make_label


def blocks(text: str, page: int = 1) -> list[Block]:
    return [Block(line, page) for line in text.strip().splitlines()]


def chunk(found: list[Block], rules: LabelRules, structure: str, **sizes: int) -> list[Chunk]:
    limits = {"max_words": 380, "min_words": 0, "overlap_words": 40} | sizes
    return chunk_sections(
        split_sections(found, rules.structures[structure]), make_label(), **limits
    )


def test_gagas_paragraphs_carry_number_and_authority(rules: LabelRules) -> None:
    page_1 = blocks("""
Chapter 3: Ethics ........ 25
Chapter 3: Ethics
Requirements: General
3.18 Auditors must do this.
Application Guidance: General
3.21 Consider that.
""")
    page_2 = blocks("Chapter 3: Ethics\nIt continues here.", page=2)

    first, second = chunk(page_1 + page_2, rules, "gagas")

    assert (first.refs, first.authority) == (["3.18"], "mandatory")
    assert first.path == ["Chapter 3: Ethics", "Requirements: General", "3.18"]
    assert (second.refs, second.authority) == (["3.21"], "guidance")
    # The repeated page header neither starts a section nor ends up in the text.
    assert second.lines == [(1, "3.21 Consider that."), (2, "It continues here.")]


def test_a_new_chapter_clears_the_authority_of_the_last_one(rules: LabelRules) -> None:
    found = blocks("""
Chapter 1: A
Requirement: X
1.01 Must.
Chapter 2: B
2.01 Background.
""")
    assert [c.authority for c in chunk(found, rules, "gagas")] == ["mandatory", "unspecified"]


def test_iia_subheadings_inherit_the_standard_number(rules: LabelRules) -> None:
    found = blocks("""
Domain II: Ethics
Principle 1 Demonstrate Integrity
Standard 1.1 Honesty
Requirements
Body one.
Considerations for Implementation
Body two.
""")
    result = chunk(found, rules, "iia")
    assert [(c.refs, c.authority) for c in result] == [
        (["1.1"], "mandatory"),
        (["1.1"], "guidance"),
    ]


def test_tiny_siblings_merge_and_keep_every_number(rules: LabelRules) -> None:
    found = blocks("Chapter 1: A\n1.01 One.\n1.02 Two.\n1.03 Three.")
    (merged,) = chunk(found, rules, "gagas", min_words=10)
    assert merged.refs == ["1.01", "1.02", "1.03"]
    assert "1.01-1.03" in merged.cite()


def test_tiny_requirements_never_merge_with_guidance(rules: LabelRules) -> None:
    found = blocks("# A\n## 1 B\n### Requirements\nMust.\n### Guidance\nMay.")
    result = chunk(found, rules, "markdown", min_words=100)
    assert [c.authority for c in result] == ["mandatory", "guidance"]


def test_long_sections_split_between_lines_with_overlap(rules: LabelRules) -> None:
    lines = [f"line {n} has five words" for n in range(10)]
    result = chunk(
        blocks("# A\n" + "\n".join(lines)), rules, "markdown", max_words=20, overlap_words=5
    )
    assert all(len(c.text.split()) <= 20 for c in result)
    assert result[1].lines[0] == result[0].lines[-1]
    assert {text for c in result for _, text in c.lines} == set(lines)


def test_a_table_is_never_cut(rules: LabelRules) -> None:
    table = Block("\n".join(f"| row {n} | value |" for n in range(50)), 1)
    found = [Block("# A", 1), Block("before", 1), table, Block("after", 1)]
    result = chunk(found, rules, "markdown", max_words=20, overlap_words=0)
    assert [c.text for c in result] == ["before", table.text, "after"]
