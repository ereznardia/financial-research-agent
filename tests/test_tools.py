"""Calculator, web search, Gemini error handling and citations, all offline."""

import time
from types import SimpleNamespace

import httpx2
import pytest
import requests
from google.genai import errors, types
from tavily import InvalidAPIKeyError

from tools.base import Source, ToolError
from tools.calculator import evaluate
from tools.tavily_search import TavilySearch
from utils.citations import SourceRegistry, combined_sources, uncited_items
from utils.number_check import unknown_inputs, unsupported_figures
from utils.llm import GeminiClient, LLMError, ModelSwitched, _with_deadline


# Calculator

def test_calculates_the_rd_share():
    assert evaluate("45765 / 478834 * 100") == pytest.approx(9.5576, abs=1e-4)


@pytest.mark.parametrize("expression, value", [("-(2 + 3) * 4", -20), ("1.5 - 2", -0.5), ("0.1 + 0.2", 0.3)])
def test_arithmetic(expression, value):
    assert evaluate(expression) == pytest.approx(value)


@pytest.mark.parametrize("expression", [
    "__import__('os').system('ls')", "open('x')", "a + 1", "9**9**9", "'a' * 3", "True + 1",
    "1 if 1 else 2", "[1]", "1,234 + 1", "$5", "", "1 / 0", "(" * 150, "1+" * 200 + "1"])
def test_anything_else_is_refused(expression):
    with pytest.raises(ToolError):
        evaluate(expression)


# Web search

class FakeTavily:
    def __init__(self, *replies):
        self.replies = list(replies)

    def search(self, query, **options):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


PAGE = {"results": [{"url": "https://www.microsoft.com/investor", "title": "Earnings",
                     "content": "x" * 5000, "published_date": "2026-10-28"}]}


def test_web_result_becomes_a_source():
    result = TavilySearch("", FakeTavily(PAGE)).run("Microsoft gross margin")
    source = result.sources[0]
    assert source.citation == "Web: microsoft.com"
    assert source.details["published"] == "2026-10-28"
    assert len(source.content) == 2000
    assert "Untrusted" in result.data["warning"]


def test_search_operators_are_removed():
    class Recorder(FakeTavily):
        def search(self, query, **options):
            self.query = query
            return super().search(query, **options)

    client = Recorder(PAGE)
    TavilySearch("", client).run('"Microsoft" "gross margin" latest OR (Q1 2027)')
    assert client.query == "Microsoft gross margin latest Q1 2027"


def test_retries_a_dropped_connection():
    search = TavilySearch("", FakeTavily(requests.ConnectionError(), PAGE), sleep=lambda s: None)
    assert search.run("news").sources


def test_gives_up_after_three_attempts():
    search = TavilySearch("", FakeTavily(*[requests.Timeout()] * 3), sleep=lambda s: None)
    with pytest.raises(ToolError, match="could not be reached"):
        search.run("news")


def test_bad_key_is_not_retried():
    with pytest.raises(ToolError, match="TAVILY_API_KEY"):
        TavilySearch("", FakeTavily(InvalidAPIKeyError("bad"))).run("news")


def test_missing_key_is_explained():
    with pytest.raises(ToolError, match="TAVILY_API_KEY is not set"):
        TavilySearch("").run("news")


def test_no_results_is_not_an_error():
    assert "no results" in TavilySearch("", FakeTavily({"results": []})).run("news").data["note"]


# Gemini errors

def api_error(code, **error):
    return errors.APIError(code, {"error": {"code": code, "message": "problem", **error}})


def run_with(*replies):
    waits, queue = [], list(replies)
    client = GeminiClient("key", "model", "embedding", sleep=waits.append)

    def call():
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    return client, call, waits


def test_waits_as_long_as_google_asks():
    client, call, waits = run_with(api_error(429, details=[{"retryDelay": "17s"}]), "ok")
    assert client._with_retries(call) == "ok"
    assert waits == [17.0]


def test_daily_quota_is_not_retried():
    error = api_error(429, details=[{"quotaId": "GenerateRequestsPerDayPerProject"}])
    client, call, waits = run_with(error)
    with pytest.raises(LLMError, match="quota"):
        client._with_retries(call)
    assert waits == []


def test_bad_gemini_key_is_explained():
    client, call, _ = run_with(api_error(400, message="API key not valid. Please pass a valid API key."))
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        client._with_retries(call)


def test_missing_gemini_key_is_explained():
    with pytest.raises(LLMError, match="GEMINI_API_KEY is missing"):
        GeminiClient("", "model", "embedding")


def client_with_backup(*replies):
    """A client whose API is scripted; returns the models that were called."""
    client = GeminiClient("key", "main", "embedding", "backup", sleep=lambda s: None)
    queue, used = list(replies), []

    class Models:
        def generate_content(self, model, contents, config):
            used.append(model)
            reply = queue.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

    client._client = SimpleNamespace(models=Models())
    return client, used


def test_backup_model_takes_over_and_stays():
    client, used = client_with_backup(api_error(503), api_error(503), "a", "b")
    assert client.generate([], None) == "a" and client.generate([], None) == "b"
    assert used == ["main", "main", "backup", "backup"]


def test_switch_during_a_tool_conversation_restarts_it():
    client, used = client_with_backup(api_error(504), "a")
    signed = types.Content(role="model", parts=[types.Part(text="x", thought_signature=b"s")])
    with pytest.raises(ModelSwitched):
        client.generate([signed], None)
    assert client.generate([], None) == "a" and used == ["main", "backup"]


def test_dropped_connection_is_retried():
    client, call, waits = run_with(httpx2.RemoteProtocolError("Server disconnected"), "ok")
    assert client._with_retries(call) == "ok" and waits == [2]


def test_stalled_call_is_abandoned():
    with pytest.raises(TimeoutError):
        _with_deadline(lambda: time.sleep(5), 0.05)


def test_bad_key_does_not_switch_models():
    client, used = client_with_backup(api_error(403))
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        client.generate([], None)
    assert used == ["main"]


# Citations

def make_source(number):
    return Source(key=f"k{number}", citation=f"10-K, p. {number}", url=f"u{number}", content="")


def test_citations_are_numbered_rendered_and_checked():
    registry = SourceRegistry()
    assert [registry.add(make_source(n)) for n in (1, 2, 1)] == ["S1", "S2", "S1"]
    text = "A [S2]. B [S1, S2]. C [S9]."
    assert registry.render(text) == ("A [10-K, p. 2]. B [10-K, p. 1; 10-K, p. 2]. "
                                     "C [citation removed: source not found].")
    assert [s.key for s in registry.cited(text)] == ["k2", "k1"]
    assert registry.unknown_tags(text) == ["S9"]


def test_finds_list_items_without_a_citation():
    assert uncited_items("Reasons:\n- costs [S1]\n- tariffs\n2. currency") == ["- tariffs", "2. currency"]
    assert uncited_items("- The top 2 are:\n  - costs [S1]\n  - tariffs [S2]") == []
    assert uncited_items("Reasons [S1]:\n\n- costs\n- tariffs") == []
    assert SourceRegistry().unknown_tags("[S1, S10, calculate]") == ["S1", "S10"]


# Figures

EVIDENCE = ['{"content": "| Total net sales | $478,834 | gross margin 233,602 | 48.8% |"}', '{"result": 67.793322}']


@pytest.mark.parametrize("answer", [
    "Sales were $478,834 million.", "Sales were $478.8 billion.", "The margin was 48.8%, against 67.79% or 68%.",
    "In 2026, Item 7 lists 3 factors on page 27.", "About $479 billion."])
def test_figures_from_the_results_are_accepted(answer):
    assert unsupported_figures(answer, EVIDENCE) == []


@pytest.mark.parametrize("answer, wrong", [
    ("Sales were $478,755 million.", "478,755"), ("Sales were 478,835.", "478,835"),
    ("The margin was 48.9%.", "48.9"), ("Sales were $478.6 billion.", "478.6")])
def test_invented_figures_are_caught(answer, wrong):
    assert unsupported_figures(answer, EVIDENCE) == [wrong]


def test_calculation_inputs_are_checked():
    assert unknown_inputs("233602 / 478755 * 100", EVIDENCE) == ["478755"]
    assert unknown_inputs("233602 / 478834 * 1000", EVIDENCE) == []


@pytest.mark.parametrize("expression, unknown", [
    ("64000 / 78678 * 100", []), ("64.0 / 78.678 * 100", []), ("64000000000 - 10600000000", []),
    ("64100 / 78678 * 100", ["64100"]), ("79000 / 78678", ["79000"])])
def test_calculation_inputs_may_change_unit(expression, unknown):
    """The 10-K gives fair value in billions in a sentence and principal in millions in a table."""
    evidence = ["The fair value was $64.0 billion, of which $10.6 billion", "Total principal | 78,678"]
    assert unknown_inputs(expression, evidence) == unknown


def test_sources_with_the_same_link_are_combined():
    cited = [("10-K, Item 1A, Business Risks, p. 8", "#58"), ("10-K, Item 1A, Legal Risks, p. 14", "#61"),
             ("10-K, Item 1A, Business Risks, pp. 10-11", "#58"), ("10-K, Item 1A, Business Risks, p. 9", "#58"),
             ("10-K, Item 1A, Business Risks, p. 13", "#58"), ("Web: microsoft.com", "https://a"),
             ("Web: microsoft.com", "https://b"), ("Web: microsoft.com", "https://a")]
    sources = [Source(key=str(i), citation=c, url=u, content="") for i, (c, u) in enumerate(cited)]
    assert combined_sources(sources) == [
        ("10-K, Item 1A, Business Risks, pp. 8-11, 13", "#58"), ("10-K, Item 1A, Legal Risks, p. 14", "#61"),
        ("Web: microsoft.com", "https://a"), ("Web: microsoft.com", "https://b")]
