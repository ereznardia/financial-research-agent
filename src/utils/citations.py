"""Number the sources tools return, and check the ones an answer cites.

The model cites short tags such as [S3]. Code turns them into real citations,
so a page number or link can never be invented by the model.
"""

import re

from tools.base import Source

_PAGES = re.compile(r", pp?\. (\d+)(?:-(\d+))?$")   # the end of a 10-K citation
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s")
# Also matches tags with extra words, such as "[S1, S3, calculate]".
_TAG = re.compile(r"\[([^\[\]]*\bS\d+\b[^\[\]]*)\]")


class SourceRegistry:
    """All sources seen while answering one question."""

    def __init__(self) -> None:
        self._sources: dict[str, Source] = {}   # "S1" -> source
        self._tags: dict[str, str] = {}         # source key -> "S1"

    def __len__(self) -> int:
        return len(self._sources)

    def add(self, source: Source) -> str:
        """Register a source and return its tag. Repeats keep their first tag."""
        if source.key not in self._tags:
            tag = f"S{len(self._tags) + 1}"
            self._tags[source.key] = tag
            self._sources[tag] = source
        return self._tags[source.key]

    def cited(self, text: str) -> list[Source]:
        """Known sources cited in the text, in order of first use."""
        return [self._sources[t] for t in dict.fromkeys(_tags_in(text)) if t in self._sources]

    def unknown_tags(self, text: str) -> list[str]:
        """Cited tags that no tool returned."""
        return [t for t in dict.fromkeys(_tags_in(text)) if t not in self._sources]

    def render(self, text: str) -> str:
        """Replace tags with readable citations, dropping unknown ones."""
        def replace(match: re.Match[str]) -> str:
            tags = re.findall(r"\bS\d+\b", match[1])
            labels = dict.fromkeys(self._sources[t].citation for t in tags if t in self._sources)
            return f"[{'; '.join(labels)}]" if labels else "[citation removed: source not found]"
        return _TAG.sub(replace, text)


def combined_sources(sources: list[Source]) -> list[tuple[str, str]]:
    """(citation, link) pairs, joining the pages of sources that share a place and a link."""
    places: dict[tuple[str, str], set[int]] = {}
    for source in sources:
        match = _PAGES.search(source.citation)
        place = source.citation[:match.start()] if match else source.citation
        pages = places.setdefault((place, source.url), set())
        if match:
            pages.update(range(int(match[1]), int(match[2] or match[1]) + 1))
    return [(f"{place}, {_page_label(pages)}" if pages else place, url)
            for (place, url), pages in places.items()]


def _page_label(pages: set[int]) -> str:
    """Pages as ranges, e.g. "pp. 8-10, 12". Pages that were not cited stay out."""
    ranges: list[list[int]] = []
    for page in sorted(pages):
        if ranges and page == ranges[-1][1] + 1:
            ranges[-1][1] = page
        else:
            ranges.append([page, page])
    label = ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
    return f"{'p.' if len(pages) == 1 else 'pp.'} {label}"


def uncited_items(text: str) -> list[str]:
    """List items without a citation, unless the line introducing the list has one.

    An item ending in ":" introduces a nested list, so it makes no claim itself.
    """
    missing, intro_cited = [], False
    for line in text.splitlines():
        if not line.strip():
            continue
        if not _LIST_ITEM.match(line) or line.rstrip().endswith(":"):
            intro_cited = bool(_TAG.search(line))
        elif not intro_cited and not _TAG.search(line):
            missing.append(line.strip())
    return missing


def _tags_in(text: str) -> list[str]:
    return [tag for group in _TAG.findall(text) for tag in re.findall(r"\bS\d+\b", group)]
