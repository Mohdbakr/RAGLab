"""Tests for reading catalogs and documents, including a generated PDF."""

from __future__ import annotations

from pathlib import Path

import pytest
from fpdf import FPDF

from auditbrain.core.exceptions import CatalogError, ReadError
from auditbrain.domain.chunking import split_sections
from auditbrain.domain.labels import LabelRules, check_label
from auditbrain.services.library import load_catalog, read_document
from tests.conftest import PROJECT


def write_pdf(path: Path, pages: list[list[str]], table: list[list[str]] | None = None) -> None:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)
    for number, lines in enumerate(pages, start=1):
        pdf.add_page()
        pdf.cell(text=f"Page {number} Sample Standards", new_x="LMARGIN", new_y="NEXT")
        for line in lines:
            pdf.cell(text=line, new_x="LMARGIN", new_y="NEXT")
        if table and number == 1:
            with pdf.table() as drawn:
                for row in table:
                    drawn.row(row)
            pdf.cell(text="After the table.", new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))


def test_pdf_keeps_pages_and_tables_and_drops_running_headers(tmp_path: Path) -> None:
    path = tmp_path / "doc.pdf"
    write_pdf(
        path,
        [
            [f"{n}.01 Paragraph {word}."]
            for n, word in enumerate(["one", "two", "three", "four"], 1)
        ],
        table=[["Frequency", "Sample"], ["Daily", "25"], ["Weekly", "5"]],
    )

    blocks = read_document(path)

    assert [(b.page, b.text) for b in blocks] == [
        (1, "1.01 Paragraph one."),
        (1, "| Frequency | Sample |\n| Daily | 25 |\n| Weekly | 5 |"),
        (1, "After the table."),
        (2, "2.01 Paragraph two."),
        (3, "3.01 Paragraph three."),
        (4, "4.01 Paragraph four."),
    ]


def test_an_iia_style_pdf_yields_numbered_labelled_sections(
    tmp_path: Path, rules: LabelRules
) -> None:
    path = tmp_path / "standards.pdf"
    write_pdf(path, [["Standard 1.1 Sample Title", "Requirements", "Auditors must do this."]])
    (section,) = split_sections(read_document(path), rules.structures["iia-standards"])[1:]
    assert (section.refs, section.authority) == (["1.1"], "mandatory")


def test_the_shipped_catalog_is_valid_apart_from_its_unconfirmed_rights(rules: LabelRules) -> None:
    entries = load_catalog(PROJECT / "library")
    assert entries
    for entry in entries:
        assert [p.split(":")[0] for p in check_label(entry, rules)[1]] == ["rights"]


def test_text_pages_follow_their_markers(tmp_path: Path) -> None:
    path = tmp_path / "doc.md"
    path.write_text("<!-- page 7 -->\nOne\n\n| a | b |\n| c | d |\n<!-- page 8 -->\nTwo\n")
    assert [(b.page, b.text) for b in read_document(path)] == [
        (7, "One"),
        (7, "| a | b |\n| c | d |"),
        (8, "Two"),
    ]


@pytest.mark.parametrize(
    ("name", "content"),
    [("a.docx", b"x"), ("a.pdf", b"not a pdf"), ("a.md", b""), ("a.txt", b"\xff")],
)
def test_unreadable_files_raise_a_read_error(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)
    with pytest.raises(ReadError, match=name):
        read_document(path)


@pytest.mark.parametrize(
    "content", ["documents: 3", "- a", "a: [", "documents: [{id: x}, {id: x}]"]
)
def test_a_broken_catalog_raises_a_catalog_error(tmp_path: Path, content: str) -> None:
    (tmp_path / "catalog.yaml").write_text(content)
    with pytest.raises(CatalogError):
        load_catalog(tmp_path)
