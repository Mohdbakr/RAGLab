"""Read what's in a library folder: its catalog, the label rules, and the documents."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import pdfplumber
import yaml
from pydantic import ValidationError

from auditbrain.core.exceptions import CatalogError, ReadError
from auditbrain.domain.labels import LabelRules
from auditbrain.domain.models import Block

_PAGE_MARKER = re.compile(r"^<!-- page (\d+) -->$")
_DIGITS = re.compile(r"\d+")


def load_yaml(path: Path) -> Any:
    """Parse a YAML file, or raise a CatalogError that names it."""
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as e:
        raise CatalogError(f"Could not read {path}: {e}") from e


def load_rules(path: Path) -> LabelRules:
    """Load the approved label lists and document structures."""
    try:
        return LabelRules.model_validate(load_yaml(path))
    except ValidationError as e:
        raise CatalogError(f"Invalid label rules in {path}: {e}") from e


def load_catalog(library: Path) -> list[dict[str, Any]]:
    """Load the raw catalog entries. Each is validated on its own later, by sync."""
    path = library / "catalog.yaml"
    data = load_yaml(path)
    entries = data.get("documents") if isinstance(data, dict) else None
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise CatalogError(f"{path} must have a 'documents' list")
    ids = Counter(str(e.get("id")) for e in entries)
    if repeated := [i for i, n in ids.items() if n > 1]:
        raise CatalogError(f"{path} uses an id more than once: {', '.join(repeated)}")
    return entries


def read_document(path: Path) -> list[Block]:
    """Read a PDF, Markdown or text file into lines and whole tables, page by page."""
    try:
        if path.suffix.lower() == ".pdf":
            blocks = _read_pdf(path)
        elif path.suffix.lower() in {".md", ".txt"}:
            blocks = _read_text(path.read_text(encoding="utf-8"))
        else:
            raise ReadError(f"{path.name}: only .pdf, .md and .txt files are supported")
    except ReadError:
        raise
    except Exception as e:  # pdfplumber surfaces many parser-specific errors
        raise ReadError(f"{path.name}: could not be read: {e}") from e
    if not blocks:
        raise ReadError(f"{path.name}: no text found (a scanned PDF needs OCR first)")
    return blocks


def _read_text(text: str) -> list[Block]:
    """Read text whose pages are marked with ``<!-- page N -->`` lines."""
    blocks: list[Block] = []
    page = 1
    in_table = False
    for raw in text.splitlines():
        line = raw.strip()
        if marker := _PAGE_MARKER.match(line):
            page = int(marker[1])
            in_table = False
        elif not line:
            in_table = False
        elif line.startswith("|") and in_table:
            blocks[-1] = Block(text=f"{blocks[-1].text}\n{line}", page=page)
        else:
            blocks.append(Block(text=line, page=page))
            in_table = line.startswith("|")
    return blocks


def _read_pdf(path: Path) -> list[Block]:
    pages: list[list[Block]] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            pages.append(_read_pdf_page(page, number))
            page.close()  # frees the parsed layout; long PDFs run out of memory otherwise
    return _drop_repeated_edges(pages)


def _read_pdf_page(page: Any, number: int) -> list[Block]:
    """Read one page top to bottom, keeping each table as one block."""
    x0, page_top, x1, page_bottom = page.bbox
    blocks: list[Block] = []
    top = page_top

    def add_text(until: float) -> None:
        if until > top:
            text = page.crop((x0, top, x1, until)).extract_text() or ""
            blocks.extend(Block(t.strip(), number) for t in text.splitlines() if t.strip())

    for table in sorted(page.find_tables(), key=lambda t: t.bbox[1]):
        rows = [[(cell or "").replace("\n", " ").strip() for cell in r] for r in table.extract()]
        # A box drawn around a paragraph also counts as a "table"; leave those as text.
        if len(rows) < 2 or len(rows[0]) < 2 or table.bbox[1] < top:
            continue
        add_text(table.bbox[1])
        blocks.append(Block("\n".join("| " + " | ".join(r) + " |" for r in rows), number))
        top = min(table.bbox[3], page_bottom)
    add_text(page_bottom)
    return blocks


def _drop_repeated_edges(pages: list[list[Block]]) -> list[Block]:
    """Drop headers and footers: first or last lines repeated on over half the pages.

    Digits are ignored when comparing, so "Page 12" and "Page 13" count as the same.
    """

    def key(block: Block) -> str:
        return _DIGITS.sub("#", block.text)

    counts = Counter(k for page in pages for k in {key(b) for b in page[:2] + page[-2:]})
    repeated = {k for k, n in counts.items() if n >= 4 and n > len(pages) / 2}
    kept: list[Block] = []
    for page in pages:
        last = len(page) - 1
        kept += [
            b for i, b in enumerate(page) if not ((i < 2 or i > last - 2) and key(b) in repeated)
        ]
    return kept
