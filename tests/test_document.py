"""Parsing, tables, chunking and retrieval, checked against the real filing."""

import pytest
from lxml import html

from tools.base import ToolError
from utils.chunker import DEFAULT_MAX_TOKENS, build_chunks, estimate_tokens
from utils.config import Settings
from utils.filing_parser import parse_filing
from utils.index import FilingIndex
from utils.llm import LLMError
from utils.tables import parse_table


def table_in(chunks, section, text):
    return next(c for c in chunks if c.is_table and text in c.text
                and section in (c.location.section, c.location.part))


def row(chunk, label):
    """Map a table row to its column names."""
    lines = [[cell.strip() for cell in line.strip("| ").split(" | ")]
             for line in chunk.text.splitlines() if line.startswith("|")]
    header = next(l for l in chunk.text.splitlines() if l.startswith("|"))
    names = [cell.strip() for cell in header.strip("|").split("|")][1:]
    return dict(zip(names, next(line for line in lines if line[0] == label)[1:]))


# Structure

def test_finds_every_item_and_note(blocks):
    items = ["1", "1A", "1B", "1C", "2", "3", "4", "5", "7", "7A", "8", "9", "9A", "9B", "9C",
             "10", "11", "12", "13", "14", "15", "16"]   # Item 6 is "[Reserved]"
    assert {f"Item {i}" for i in items} <= {b.location.section for b in blocks}
    assert {f"Note {n}" for n in range(1, 15)} <= {b.location.part for b in blocks}


def test_every_page_is_numbered(blocks):
    assert {b.page for b in blocks if b.page} == set(range(1, 64))


def test_pages_agree_with_the_table_of_contents(blocks):
    first_page = {}
    for block in blocks:
        first_page.setdefault(block.location.section, block.page)
    expected = {"Item 1A": 5, "Item 5": 22, "Item 7": 24, "Item 7A": 30, "Item 8": 31}
    assert {k: first_page[k] for k in expected} == expected


def test_hidden_xbrl_data_is_not_read_as_text(blocks):
    assert not any("fasb.org" in b.text for b in blocks)


def test_rejects_a_file_that_is_not_a_10k(tmp_path):
    page = tmp_path / "page.htm"
    page.write_text("<html><body><div>Hello</div></body></html>")
    with pytest.raises(ValueError, match="does not look like a 10-K"):
        parse_filing(page)


# Tables

def test_income_statement_keeps_rows_and_years(chunks):
    table = table_in(chunks, "Item 8", "Total operating expenses")
    assert row(table, "Research and development") == {
        "Years Ended / September 26, 2026": "45,765",
        "Years Ended / September 27, 2025": "34,550",
        "Years Ended / September 28, 2024": "31,370"}
    assert row(table, "Total net sales")["Years Ended / September 26, 2026"] == "478,834"


def test_margin_percentages_inherit_years_from_the_table_above(chunks):
    table = table_in(chunks, "Item 7", "Total gross margin percentage")
    assert row(table, "Total gross margin percentage") == {"2026": "48.8%", "2025": "46.9%", "2024": "46.2%"}


def test_change_columns_name_their_years(chunks):
    table = table_in(chunks, "Item 7", "Greater China")
    assert row(table, "Greater China") == {
        "2026": "82,378", "Change 2025 to 2026": "28%", "2025": "64,377",
        "Change 2024 to 2025": "(4)%", "2024": "66,952"}


def test_rowspan_headers_stay_above_their_columns(chunks):
    table = table_in(chunks, "Note 10", "Total term debt principal |  |")
    assert row(table, "Total term debt")["2026 / Amount (in millions)"] == "78,114"


def test_table_keeps_the_sentence_that_gives_its_units(chunks):
    for year in ("2026", "2025", "2024"):
        assert "(in millions)" in table_in(chunks, "Note 14", f"{year} / Americas").text


def test_split_symbols_are_joined():
    element = html.fromstring(
        "<table><tr><td></td><td colspan='2'>2026</td><td colspan='2'>2025</td></tr>"
        "<tr><td>Cost</td><td>$</td><td>(5</td><td>7</td><td>%</td></tr></table>")
    assert parse_table(element).to_markdown().splitlines()[-1] == "| Cost | $(5 | 7% |"


# Chunks

def test_chunks_respect_the_size_limit_except_tables(chunks):
    # Joining paragraphs adds a few characters, hence the small margin.
    assert max(estimate_tokens(c.text) for c in chunks if not c.is_table) <= DEFAULT_MAX_TOKENS + 10


@pytest.mark.parametrize("size", [100, 300, 1000])
def test_chunks_never_lose_text_or_mix_sections(blocks, size):
    def words_by_heading(items):
        words = {}
        for item in items:
            words.setdefault(item.location, set()).update(item.text.split())
        return words

    chunks = build_chunks(blocks, size)
    assert words_by_heading(chunks) == words_by_heading(blocks)
    assert sum(len(c.text.split()) for c in chunks) >= sum(len(b.text.split()) for b in blocks)


def test_chunks_are_linked_to_their_neighbours(chunks):
    assert chunks[0].next_id == chunks[1].id and chunks[1].previous_id == chunks[0].id


# Retrieval and cross-references

def test_search_finds_rd_expense(document_qa):
    sources = document_qa.search(query="research and development expense and total net sales").sources
    assert any("45,765" in s.content for s in sources)


def test_section_filter(document_qa, index):
    sources = document_qa.search(query="income taxes", section="note 8").sources
    assert sources and index.by_id[sources[0].key].location.part == "Note 8"


def test_follows_a_reference_to_a_note(document_qa):
    sources = document_qa.search(query="effective tax rate State Aid Decision", section="Item 7").sources
    followed = [s for s in sources if "followed_reference" in s.details]
    assert any("Note 8" in s.citation for s in followed)


def test_commentary_brings_its_table_along(document_qa, index):
    commentary = next(c for c in index.chunks if c.text.startswith("R&D expense increased during 2026"))
    found = document_qa._with_tables([commentary])
    assert "$45,765" in found[1].text


def test_resolves_internal_links(index):
    link = next(r for c in index.chunks for r in c.references if r.startswith("#"))
    assert index.resolve_reference(link)


def test_outline_lists_risk_factors_in_order(document_qa):
    sources = document_qa.outline("Item 1A").sources
    starts = ["global and regional economic conditions", "political events, trade", "highly competitive"]
    assert all(start in s.content for start, s in zip(starts, sources))
    assert "18" in sources[-1].citation or "19" in sources[-1].citation


def test_citation_links_to_an_id_in_the_filing(document_qa):
    page = Settings().filing_path.read_text(encoding="utf-8")
    for source in document_qa.search(query="gross margin").sources:
        assert f'id="{source.url.split("#")[1]}"' in page


def test_unknown_section_is_reported(document_qa):
    with pytest.raises(ToolError, match="not in the filing"):
        document_qa.search(query="anything", section="Item 99")


def test_search_falls_back_to_keywords_when_embeddings_fail(chunks, index):
    class BrokenEmbedder:
        name = "fake"                       # same name, so the stored index is reused

        def query(self, text):
            raise LLMError("quota")

    broken = FilingIndex(chunks, BrokenEmbedder(), index_dir=None)
    assert any("45,765" in c.text for c in broken.search("research and development expense", 5))
