"""Convert the filing's HTML tables to Markdown without losing their structure.

SEC tables are laid out for looks: "$ 45,765" and "32 %" are split over several
cells, and headers span groups of narrow columns. Cells are therefore placed on
the table's real column grid, merged into values, and matched to their headers.
"""

import re
from dataclasses import dataclass, field

from lxml.html import HtmlElement

_SPACES = re.compile(r"[\s\u200b]+")
_YEAR = re.compile(r"^(?:[A-Z][a-z]+ \d{1,2}, ?)?20\d\d$")

_VALUE = re.compile(r"^[$(]*[\d.,]+[)%]*$|^\$?[—–-]%?$")


def element_text(element: HtmlElement) -> str:
    """Visible text of an element, treating <br> and nested blocks as spaces."""
    parts: list[str] = []

    def walk(node: HtmlElement) -> None:
        if not isinstance(node.tag, str):  # comments
            return
        is_break = node.tag in ("br", "div", "p")
        if is_break:
            parts.append(" ")
        parts.append(node.text or "")
        for child in node:
            walk(child)
            parts.append(child.tail or "")
        if is_break:
            parts.append(" ")

    walk(element)
    return _SPACES.sub(" ", "".join(parts)).strip()


@dataclass
class Cell:
    """A value and the grid columns (inclusive) it occupies."""

    start: int
    end: int
    text: str

    def overlaps(self, start: int, end: int) -> bool:
        return self.start <= end and start <= self.end


@dataclass
class Table:
    """A parsed table: header rows, then rows that each start with a label."""

    headers: list[list[Cell]] = field(default_factory=list)
    rows: list[list[Cell]] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.rows and not self.headers

    def columns(self) -> list[tuple[int, int]]:
        """Value columns, found by merging overlapping cells of the data rows."""
        spans = sorted((c.start, c.end) for row in self.rows for c in row if c.start > 0)
        merged: list[tuple[int, int]] = []
        for start, end in spans:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def column_names(self) -> list[str]:
        """Join the header cells above each column, e.g. "2026 / Amount"."""
        columns = self.columns()
        names = []
        for start, end in columns:
            parts = [c.text for row in self.headers for c in row
                     if c.start > 0 and c.overlaps(start, end)]
            names.append(" / ".join(dict.fromkeys(parts)))
        # A bare "Change" column sits between the two years it compares.
        for i in range(1, len(names) - 1):
            if names[i] == "Change":
                names[i] = f"Change {names[i + 1]} to {names[i - 1]}"
        return names

    def to_markdown(self) -> str:
        columns = self.columns()
        corner = " ".join(c.text for row in self.headers for c in row if c.start == 0)
        lines = [_line([corner, *self.column_names()]), _line(["---"] * (len(columns) + 1))]
        for row in self.rows:
            label = " ".join(c.text for c in row if c.start == 0)
            values = [" ".join(c.text for c in row if c.start > 0 and c.overlaps(*column))
                      for column in columns]
            lines.append(_line([label, *values]))
        return "\n".join(lines)


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"


def _read_rows(table: HtmlElement) -> list[list[Cell]]:
    """Place every cell on the column grid, honouring colspan and rowspan."""
    rows: list[list[Cell]] = []
    blocked: dict[int, int] = {}     # column -> further rows taken by a rowspan
    for tr in table.iter("tr"):
        cells: list[Cell] = []
        still_blocked = {c: left - 1 for c, left in blocked.items() if left > 1}
        column = 0
        for td in tr.xpath("./td|./th"):
            while column in blocked:
                column += 1
            width, height = int(td.get("colspan") or 1), int(td.get("rowspan") or 1)
            if height > 1:
                still_blocked |= {c: height - 1 for c in range(column, column + width)}
            if text := element_text(td):
                cells.append(Cell(column, column + width - 1, text))
            column += width
        blocked = still_blocked
        if cells:
            rows.append(_merge_symbols(cells))
    return rows


def _merge_symbols(cells: list[Cell]) -> list[Cell]:
    """Attach a lone "$" to the value after it, and "%" or ")" to the one before."""
    merged: list[Cell] = []
    for cell in cells:
        previous = merged[-1] if merged else None
        if previous and previous.text == "$":
            merged[-1] = Cell(previous.start, cell.end, "$" + cell.text)
        elif previous and previous.start > 0 and cell.text in ("%", ")", ")%"):
            merged[-1] = Cell(previous.start, cell.end, previous.text + cell.text)
        else:
            merged.append(cell)
    return merged


def _is_header_text(text: str) -> bool:
    return bool(_YEAR.match(text)) or not _VALUE.match(text)


def parse_table(element: HtmlElement) -> Table:
    """Read a <table>. Leading rows without a row label are its headers."""
    rows = _read_rows(element)
    split = 0
    while split < len(rows) and rows[split][0].start > 0:
        split += 1
    # Some headers also label the first column ("Maturities | 2026 | 2025").
    if split == 0 and rows:
        values = rows[0][1:]
        if values and all(_is_header_text(c.text) for c in values):
            split = 1
    if split == len(rows):  # layout table made only of text
        return Table(rows=rows)
    return Table(headers=rows[:split], rows=rows[split:])


def continues(previous: Table, table: Table) -> bool:
    """True if `table` has no header and lines up with the table just above it.

    Apple prints gross margin dollars and percentages as two tables, with the
    years shown only on the first. Joined, the percentages keep their years.
    """
    if table.headers or not previous.headers:
        return False
    above, below = previous.columns(), table.columns()
    return len(above) == len(below) > 0 and all(
        a[0] <= b[1] and b[0] <= a[1] for a, b in zip(above, below))
