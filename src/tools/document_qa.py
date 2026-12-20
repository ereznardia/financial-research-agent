"""Document QA tool: searches the 10-K filing."""

from collections.abc import Mapping

from tools.base import Source, Tool, ToolError, ToolResult
from utils.chunker import Chunk
from utils.config import FILING_URL
from utils.index import FilingIndex

_RESULTS = 5
_MAX_FOLLOWED = 2
_TABLES_FOR_TOP = 2
_PREVIEW_CHARS = 350


class DocumentQA:
    """Search and outline the filing, following its cross-references."""

    def __init__(self, index: FilingIndex) -> None:
        self._index = index

    def search(self, query: str, section: str = "") -> ToolResult:
        """Find the passages that best match a query, with their related passages."""
        self._check_section(section)
        if not query.strip():
            raise ToolError("A search needs a query.")
        hits = self._index.search(query, _RESULTS, section)
        if not hits:
            return ToolResult(data={"note": "No matching passage was found in the 10-K."})
        passages = self._with_tables(self._with_continuation(hits))
        sources = [_to_source(chunk) for chunk in passages]
        sources += self._follow_references(query, passages)
        return ToolResult(sources=sources, notes=self._bonus_notes(sources))

    def _bonus_notes(self, sources: list[Source]) -> list[str]:
        """Say which bonus features contributed to a search result."""
        notes = []
        chunks = [self._index.by_id[s.key] for s in sources]
        if tables := [c for c in chunks if c.is_table]:
            pages = ", ".join(dict.fromkeys(c.pages for c in tables))
            notes.append(f"[Bonus 1: Structured Table Extraction - {len(tables)} "
                         f"table{'s' if len(tables) > 1 else ''} with rows and columns intact ({pages})]")
        notes += [f"[Bonus 4: Cross-Reference Handling - {s.details['followed_reference']}]"
                  for s in sources if "followed_reference" in s.details]
        return list(dict.fromkeys(notes))   # two passages can come from the same Note

    def outline(self, section: str) -> ToolResult:
        """List a section's headings in order, each with how its text begins."""
        self._check_section(section)
        if not section.strip():
            raise ToolError('An outline needs a section, for example "Item 1A".')
        sources, seen = [], set()
        for chunk in self._index.in_section(section):
            place = chunk.location
            if place in seen or not place.heading:
                continue
            seen.add(place)
            title = " > ".join(p for p in (place.part, place.heading, place.subheading) if p)
            preview = chunk.text[:_PREVIEW_CHARS]
            preview += "..." if len(chunk.text) > _PREVIEW_CHARS else ""
            sources.append(_to_source(chunk, content=f"{title}\n{preview}"))
        if not sources:
            return ToolResult(data={"note": f"{section} has no subheadings. Search it instead."})
        return ToolResult(sources=sources, data={
            "note": "Headings are in the filing's order. The filing does not rank them."})

    def _check_section(self, section: str) -> None:
        if section and not self._index.in_section(section):
            names = list(dict.fromkeys(c.location.section for c in self._index.chunks))
            raise ToolError(f'Section "{section}" is not in the filing. Use one of: '
                            f'{", ".join(names)}, or "Note 1" to "Note 14".')

    def _with_continuation(self, hits: list[Chunk]) -> list[Chunk]:
        """Add the passages around the top hit when its section was cut in two."""
        top = hits[0]
        chunks = list(hits)
        for neighbour_id in (top.previous_id, top.next_id):
            neighbour = self._index.by_id.get(neighbour_id)
            if neighbour and neighbour.location == top.location and neighbour not in chunks:
                chunks.append(neighbour)
        return chunks

    def _with_tables(self, chunks: list[Chunk]) -> list[Chunk]:
        """Put the figures next to the commentary.

        "R&D expense increased..." and the table with the R&D amounts are separate
        chunks under one heading, so a text hit brings that heading's table along.
        """
        found = list(chunks)
        for chunk in chunks[:_TABLES_FOR_TOP]:
            if chunk.is_table or not chunk.location.heading:
                continue
            table = next((c for c in self._index.chunks
                          if c.is_table and _same_heading(c, chunk)), None)
            if table and table not in found:
                found.append(table)
        return found

    def _follow_references(self, query: str, hits: list[Chunk]) -> list[Source]:
        """Fetch the best passage behind "see Note 8"-style references, one hop away."""
        seen = {c.id for c in hits}
        followed: list[Source] = []
        for hit in hits:
            # Notes are more specific than Items, so they get the limited slots first.
            for reference in sorted(hit.references, key=lambda r: not r.startswith("Note")):
                if len(followed) == _MAX_FOLLOWED:
                    return followed
                targets = [c for c in self._index.resolve_reference(reference) if c.id not in seen]
                best = self._index.search(query, 1, within=targets) if targets else []
                if best:
                    seen.add(best[0].id)
                    label = best[0].location.part or best[0].location.section
                    followed.append(_to_source(
                        best[0], {"followed_reference": f"{hit.citation} refers to {label}"}))
        return followed


def _same_heading(a: Chunk, b: Chunk) -> bool:
    return ((a.location.section, a.location.part, a.location.heading)
            == (b.location.section, b.location.part, b.location.heading))


def _to_source(chunk: Chunk, details: Mapping[str, str] | None = None, content: str = "") -> Source:
    anchor = chunk.anchor or chunk.section_anchor
    return Source(
        key=chunk.id,
        citation=chunk.citation,
        url=f"{FILING_URL}#{anchor}" if anchor else FILING_URL,
        content=content or chunk.text,
        details={"location": chunk.location.path, **(details or {})},
    )


def create_document_tools(index: FilingIndex, text: Mapping[str, str]) -> list[Tool]:
    """The search, and an outline for questions about what a section lists.

    They are two functions because smaller models kept searching for the word
    "outline" when it was an option of the search.
    """
    document_qa = DocumentQA(index)
    return [
        Tool(
            name="document_qa",
            description=text["document_qa"],
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": text["document_qa.query"]},
                    "section": {"type": "string", "description": text["document_qa.section"]},
                },
                "required": ["query"],
            },
            run=document_qa.search,
            describe_call=lambda args: (f"Document QA - Searching {args.get('section') or 'the whole 10-K'} "
                                        f'for "{args["query"]}"'),
        ),
        Tool(
            name="document_outline",
            description=text["document_outline"],
            parameters={
                "type": "object",
                "properties": {
                    "section": {"type": "string", "description": text["document_outline.section"]},
                },
                "required": ["section"],
            },
            run=document_qa.outline,
            describe_call=lambda args: f"Document QA - Listing the headings of {args['section']}",
        ),
    ]
