"""Cut documents at their own headings, not every N characters.

One section is one chunk where possible. Tiny neighbours are merged, long
sections are split between lines with some overlap, and a table (one block)
is never cut. Requirements and guidance never share a chunk, because telling
them apart is most of what an auditor needs from a standard.
"""

from __future__ import annotations

import re

from auditbrain.domain.labels import Level
from auditbrain.domain.models import Authority, Block, Chunk, DocumentLabel, Section

_CONTENTS_LINE = re.compile(r"(\.\s?){4,}\s*\d+$")


def split_sections(blocks: list[Block], levels: list[Level]) -> list[Section]:
    """Group a document's blocks under its headings.

    A heading identical to the one already open is a running page header, so
    it's dropped instead of starting a new section. Contents-page lines are
    dropped too: they look like headings but contain no answer.
    """
    patterns = [re.compile(level.heading) for level in levels]
    # What's currently open at each level. Inner levels inherit from outer ones.
    headings: list[str | None] = [None] * len(levels)
    refs: list[str | None] = [None] * len(levels)
    authorities: list[Authority | None] = [None] * len(levels)
    sections = [Section(path=(), refs=[], authority="unspecified")]

    for block in blocks:
        if _CONTENTS_LINE.search(block.text):
            continue
        found = next(((i, m) for i, p in enumerate(patterns) if (m := p.match(block.text))), None)
        if found is None:
            sections[-1].blocks.append(block)
            continue

        depth, match = found
        level = levels[depth]
        ref = match.groupdict().get("ref")
        heading = ref if level.keep_line and ref else block.text.lstrip("# ")
        if heading == headings[depth]:
            if level.keep_line:
                sections[-1].blocks.append(block)
            continue

        deeper = [None] * (len(levels) - depth - 1)
        headings[depth:] = [heading, *deeper]
        refs[depth:] = [ref, *deeper]
        authorities[depth:] = [
            next((a for p, a in level.authority.items() if re.search(p, block.text)), None),
            *deeper,
        ]
        nearest_ref = next((r for r in reversed(refs) if r), None)
        sections.append(
            Section(
                path=tuple(h for h in headings if h),
                refs=[nearest_ref] if nearest_ref else [],
                authority=next((a for a in reversed(authorities) if a), "unspecified"),
                blocks=[block] if level.keep_line else [],
            )
        )
    return [s for s in sections if s.blocks]


def chunk_sections(
    sections: list[Section],
    label: DocumentLabel,
    *,
    max_words: int,
    min_words: int,
    overlap_words: int,
) -> list[Chunk]:
    """Turn sections into labelled chunks of about ``max_words`` or fewer.

    A single block longer than ``max_words`` (a big table) stays whole.
    """
    return [
        Chunk(
            label=label,
            path=list(section.path),
            refs=section.refs,
            authority=section.authority,
            lines=[(b.page, b.text) for b in piece],
        )
        for section in _merge_tiny(sections, max_words=max_words, min_words=min_words)
        for piece in _split_long(section.blocks, max_words=max_words, overlap_words=overlap_words)
    ]


def _words(blocks: list[Block]) -> int:
    return sum(len(b.text.split()) for b in blocks)


def _merge_tiny(sections: list[Section], *, max_words: int, min_words: int) -> list[Section]:
    """Merge a tiny section with the sibling next to it, if both carry the same authority."""
    merged: list[Section] = []
    for section in sections:
        last = merged[-1] if merged else None
        if (
            last is not None
            and last.path
            and last.path[:-1] == section.path[:-1]
            and last.authority == section.authority
            and min(_words(last.blocks), _words(section.blocks)) < min_words
            and _words(last.blocks) + _words(section.blocks) <= max_words
        ):
            merged[-1] = Section(
                path=(*last.path[:-1], f"{last.path[-1]} / {section.path[-1]}"),
                refs=list(dict.fromkeys(last.refs + section.refs)),
                authority=last.authority,
                blocks=last.blocks + section.blocks,
            )
        else:
            merged.append(section)
    return merged


def _split_long(blocks: list[Block], *, max_words: int, overlap_words: int) -> list[list[Block]]:
    """Split between blocks, repeating the last few lines at the start of the next piece."""
    pieces: list[list[Block]] = []
    current: list[Block] = []
    fresh = 0  # blocks in `current` that aren't just overlap
    for block in blocks:
        if fresh and _words([*current, block]) > max_words:
            pieces.append(current)
            overlap: list[Block] = []
            for previous in reversed(current):
                if _words([previous, *overlap]) > overlap_words:
                    break
                overlap.insert(0, previous)
            current, fresh = overlap, 0
        current = [*current, block]
        fresh += 1
    if fresh:
        pieces.append(current)
    return pieces
