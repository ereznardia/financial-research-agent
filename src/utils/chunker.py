"""Group filing blocks into chunks for retrieval.

A chunk never mixes two sections. Long sections are cut between paragraphs,
and tables stay whole together with the sentence that introduces them.
"""

import re
from dataclasses import dataclass, field

from utils.filing_parser import Block, Location

DEFAULT_MAX_TOKENS = 500
_SENTENCE_END = re.compile(r"(?<=[.;!?”]) +(?=[A-Z“(])")


@dataclass
class Chunk:
    """A searchable passage plus the metadata needed to cite it and move around."""

    id: str
    text: str
    location: Location
    page_start: int | None
    page_end: int | None
    anchor: str
    section_anchor: str
    is_table: bool
    references: list[str] = field(default_factory=list)
    previous_id: str = ""
    next_id: str = ""

    @property
    def searchable_text(self) -> str:
        """Text with its location on top, so "this increased" has a subject."""
        return f"{self.location.path}\n\n{self.text}"

    @property
    def pages(self) -> str:
        if self.page_start is None:
            return "cover"
        if self.page_start == self.page_end:
            return f"p. {self.page_start}"
        return f"pp. {self.page_start}-{self.page_end}"

    @property
    def citation(self) -> str:
        """Short citation, e.g. "10-K, Item 8, Note 8 – Income Taxes, p. 45"."""
        place = self.location
        detail = f"{place.part} – {place.part_title}" if place.part_title else place.part
        detail = detail or (place.heading if len(place.heading) <= 60 else "")
        return ", ".join(p for p in ("10-K", place.section, detail, self.pages) if p)


def estimate_tokens(text: str) -> int:
    """Rough token count: English averages about four characters per token."""
    return len(text) // 4


def _split_long_paragraph(text: str, max_tokens: int) -> list[str]:
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if pieces and estimate_tokens(f"{pieces[-1]} {sentence}") <= max_tokens:
            pieces[-1] = f"{pieces[-1]} {sentence}"
        else:
            pieces.append(sentence)
    return pieces


def _make_chunk(number: int, blocks: list[Block], texts: list[str]) -> Chunk:
    pages = [b.page for b in blocks if b.page is not None]
    return Chunk(
        id=f"chunk-{number:04d}",
        text="\n\n".join(texts),
        location=blocks[0].location,
        page_start=min(pages, default=None),
        page_end=max(pages, default=None),
        anchor=blocks[-1].anchor if blocks[-1].is_table else blocks[0].anchor,
        section_anchor=blocks[0].section_anchor,
        is_table=blocks[-1].is_table,
        references=sorted(set().union(*(b.references for b in blocks))),
    )


def build_chunks(blocks: list[Block], max_tokens: int = DEFAULT_MAX_TOKENS) -> list[Chunk]:
    """Turn blocks into linked chunks of at most `max_tokens` (tables excepted)."""
    chunks: list[Chunk] = []
    pending: list[tuple[Block, str]] = []
    table_intro = ""                 # shared by tables that directly follow each other

    def flush() -> None:
        if pending:
            chunks.append(_make_chunk(len(chunks), [b for b, _ in pending], [t for _, t in pending]))
            pending.clear()

    for block in blocks:
        if pending and pending[-1][0].location != block.location:
            flush()
        if chunks and chunks[-1].location != block.location:
            table_intro = ""
        if block.is_table:
            # Keep only the introducing sentence with the table; it names the units.
            intro = pending.pop() if pending else None
            if intro and estimate_tokens(intro[1]) > 120:
                pending.append(intro)
                intro = None
            flush()
            if intro:
                table_intro = intro[1]
                pending.append(intro)
            text = block.text if intro or not table_intro else f"{table_intro}\n\n{block.text}"
            pending.append((block, text))
            flush()
            continue
        table_intro = ""
        for piece in _split_long_paragraph(block.text, max_tokens):
            size = sum(estimate_tokens(t) for _, t in pending)
            if pending and size + estimate_tokens(piece) > max_tokens:
                flush()
            pending.append((block, piece))
    flush()

    for left, right in zip(chunks, chunks[1:]):
        left.next_id, right.previous_id = right.id, left.id
    return chunks
