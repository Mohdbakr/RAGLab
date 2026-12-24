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


def test_iia_standards_carry_number_and_authority_across_pages(rules: LabelRules) -> None:
    page_1 = blocks("""
Domain II: Ethics and Professionalism ........ 16
Domain II: Ethics and Professionalism
Principle 1 Demonstrate Integrity
Standard 1.1 Sample Title
Requirements
Body one, as described in
Standard 9.9 Another Title, which is only mentioned here.
Considerations for Implementation
Body two.
""")
    page_2 = blocks("Domain II: Ethics and Professionalism\nIt continues here.", page=2)

    first, second = chunk(page_1 + page_2, rules, "iia-standards")

    assert (first.refs, first.authority) == (["1.1"], "mandatory")
    assert first.path[-2:] == ["Standard 1.1 Sample Title", "Requirements"]
    assert "Standard 9.9" in first.text  # a cross-reference isn't a heading
    assert (second.refs, second.authority) == (["1.1"], "guidance")
    # The repeated page header neither starts a section nor ends up in the text.
    assert second.lines == [(1, "Body two."), (2, "It continues here.")]


def test_topical_requirements_are_mandatory_and_cite_their_section(rules: LabelRules) -> None:
    found = blocks("""
GOVERNANCE: Sample Governance
Introduction.
Requirements:
A. Sample one.
B. Sample two.
CONTROLS: Sample Controls
Introduction.
""")
    intro, requirements, controls = chunk(found, rules, "iia-topical-requirement")
    assert [c.authority for c in (intro, requirements, controls)] == [
        "unspecified",
        "mandatory",
        "unspecified",
    ]
    assert requirements.cite() == "Manual, v1, GOVERNANCE: Sample Governance, p.1"


def test_nothing_in_a_user_guide_is_a_requirement(rules: LabelRules) -> None:
    found = blocks("""
Considerations
Governance Considerations
A. Sample.
Appendix B. Mapping to Frameworks
Governance Requirements
A. Sample.
""")
    assert {c.authority for c in chunk(found, rules, "iia-user-guide")} == {"guidance"}


def test_tiny_siblings_merge_and_keep_every_number(rules: LabelRules) -> None:
    found = blocks("# A\n## 1.1 X\nOne.\n## 1.2 Y\nTwo.\n## 1.3 Z\nThree.")
    (merged,) = chunk(found, rules, "markdown", min_words=10)
    assert merged.refs == ["1.1", "1.2", "1.3"]
    assert "1.1-1.3" in merged.cite()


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
