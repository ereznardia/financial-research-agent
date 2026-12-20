"""Turn the 10-K HTML into an ordered list of blocks that know where they are.

Every block (a paragraph or a table) carries its Item, Note, headings, page
number and link target, so chunks and citations never have to guess.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from lxml import html
from lxml.html import HtmlElement

from utils.tables import Table, continues, element_text, parse_table

_FOOTER = re.compile(r"^Apple Inc\. \| \d{4} Form 10-K \| (\d+)$")
_PART = re.compile(r"^PART (I{1,3}|IV)$")
_ITEM = re.compile(r"^Item (\d+[A-C]?)\. ?(.*)$")
_NOTE = re.compile(r"^Note (\d+) [–-] (.*)$")
_STATEMENT = re.compile(r"^CONSOLIDATED (?:STATEMENTS?|BALANCE SHEETS?)\b")
_FOOTNOTE = re.compile(r"^\(\d\) ?")
_TEXT_REFERENCE = re.compile(r"\b(Note \d+|Item \d+[A-C]?)\b")
_MAX_ITALIC_HEADING = 120


@dataclass(frozen=True)
class Location:
    """A position in the filing's hierarchy."""

    section: str = "Cover Page"      # "Item 7"
    section_title: str = ""          # "Management's Discussion and Analysis..."
    part: str = ""                   # a note or statement inside Item 8: "Note 8"
    part_title: str = ""             # "Income Taxes"
    heading: str = ""
    subheading: str = ""

    @property
    def path(self) -> str:
        """Readable breadcrumb, e.g. "Item 8. ... > Note 8 – Income Taxes"."""
        section = f"{self.section}. {self.section_title}" if self.section_title else self.section
        part = f"{self.part} – {self.part_title}" if self.part_title else self.part
        return " > ".join(p for p in (section, part, self.heading, self.subheading) if p)


@dataclass
class Block:
    """One paragraph or table."""

    text: str
    location: Location
    anchor: str = ""                 # id of the closest element to link to
    section_anchor: str = ""         # id that the filing's own links point to
    page: int | None = None
    is_table: bool = False
    references: set[str] = field(default_factory=set)  # "Note 8", "Item 1A", "#anchor"


def _leaves(element: HtmlElement) -> Iterator[HtmlElement]:
    """Yield paragraphs, tables and rules in order, looking inside wrappers."""
    for child in element:
        if not isinstance(child.tag, str) or child.tag in ("ix:header", "script"):
            continue
        if "display:none" in (child.get("style") or ""):  # machine-readable XBRL data
            continue
        is_wrapper = child.tag != "table" and any(
            d.tag in ("div", "table", "hr") for d in child.iterdescendants())
        if is_wrapper:
            yield from _leaves(child)
        else:
            yield child


def _heading_level(element: HtmlElement, text: str) -> int:
    """1 for bold headings, 2 for italic ones, 0 for body text."""
    spans = [s for s in element.iter("span") if element_text(s)]
    if not spans:
        return 0
    styles = [s.get("style") or "" for s in spans]
    bold = all("font-weight:700" in s for s in styles)
    italic = all("font-style:italic" in s for s in styles)
    if bold:
        return 2 if italic else 1
    # Plain italics are headings only when short; Apple also italicises a few
    # introductory paragraphs.
    if italic and len(text) <= _MAX_ITALIC_HEADING and not text.endswith("."):
        return 2
    return 0


def _first_id(element: HtmlElement) -> str:
    return next((e.get("id") for e in element.iter() if e.get("id")), "")


class _FilingReader:
    """Walks the document once, tracking the current location and page."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._location = Location()
        self._anchor = ""
        self._page_start = 0         # first block of the page being read
        self._last_table: Table | None = None

    def read(self, body: HtmlElement) -> list[Block]:
        for element in _leaves(body):
            if element.tag == "hr":
                self._page_start = len(self.blocks)
            elif element.tag == "table":
                self._add_table(element)
            else:
                self._add_text(element)
        return self.blocks

    def _close_page(self, number: int) -> None:
        # The number is printed at the bottom, so it applies to what came before.
        for block in self.blocks[self._page_start:]:
            block.page = number
        self._page_start = len(self.blocks)

    def _add_text(self, element: HtmlElement) -> None:
        text = element_text(element)
        if not text:
            if element.get("id"):
                self._anchor = element.get("id")
            return
        if footer := _FOOTER.match(text):
            self._close_page(int(footer[1]))
            return
        if self._update_location(element, text):
            self._last_table = None
            return
        if _FOOTNOTE.match(text) and self.blocks and self.blocks[-1].is_table:
            # "(1) Services net sales include..." explains the table above it.
            self.blocks[-1].text += f"\n{text}"
            self.blocks[-1].references |= self._references(element, text)
            return
        self._last_table = None
        self._append(element, text, is_table=False)

    def _add_table(self, element: HtmlElement) -> None:
        table = parse_table(element)
        if table.is_empty or self._is_contents(element):
            return
        if self._last_table and self.blocks[-1].is_table and continues(self._last_table, table):
            self._last_table.rows.extend(table.rows)
            self.blocks[-1].text = self._last_table.to_markdown()
            return
        self._last_table = table
        self._append(element, table.to_markdown(), is_table=True)

    def _is_contents(self, element: HtmlElement) -> bool:
        # The table of contents repeats every Item name, which would pollute search.
        return self._location.section == "Cover Page" and "Risk Factors" in element_text(element)

    def _append(self, element: HtmlElement, text: str, is_table: bool) -> None:
        self.blocks.append(Block(
            text=text,
            location=self._location,
            anchor=_first_id(element) or self._anchor,
            section_anchor=self._anchor,
            is_table=is_table,
            references=self._references(element, text),
        ))

    def _references(self, element: HtmlElement, text: str) -> set[str]:
        found = set(_TEXT_REFERENCE.findall(text))
        found |= {a.get("href") for a in element.iter("a") if (a.get("href") or "").startswith("#")}
        return found - {self._location.section, self._location.part}

    def _update_location(self, element: HtmlElement, text: str) -> bool:
        """Move to a new heading. Returns False if the text is not a heading."""
        level = _heading_level(element, text)
        if not level:
            return False
        here = self._location
        if _PART.match(text):
            return True
        if item := _ITEM.match(text):
            self._location = Location(section=f"Item {item[1]}", section_title=item[2])
        elif text == "SIGNATURES":
            self._location = Location(section="Signatures")
        elif here.section == "Cover Page":
            return False
        elif note := _NOTE.match(text):
            self._location = Location(here.section, here.section_title, f"Note {note[1]}", note[2])
        elif _STATEMENT.match(text):
            self._location = Location(here.section, here.section_title, text.title().replace(" Of ", " of "))
        elif text.startswith("Report of Independent Registered"):
            self._location = Location(here.section, here.section_title, "Auditor's Report")
        elif text == "Apple Inc.":   # running title above each statement
            pass
        elif level == 1:
            self._location = Location(here.section, here.section_title, here.part, here.part_title, text)
        else:
            self._location = Location(here.section, here.section_title, here.part, here.part_title,
                                      here.heading, text)
        return True


def parse_filing(path: Path) -> list[Block]:
    """Parse the filing into blocks, in reading order."""
    root = html.fromstring(path.read_bytes())
    blocks = _FilingReader().read(root.find("body"))
    if not any(b.location.section.startswith("Item") for b in blocks):
        raise ValueError(f"{path} does not look like a 10-K: no Item headings were found")
    return blocks
