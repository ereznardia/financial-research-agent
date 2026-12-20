"""Tests for the two required queries.

The offline tests replay the model's side with a script, so they check the
agent loop, the tools and the citations without using any quota. The live tests
ask the real models:  RUN_LIVE_TESTS=1 pytest tests/test_queries.py -m live -s
"""

import json
import os
import re

import pytest
from google.genai import types

from agent import FinancialResearchAgent
from main import TEST_QUERIES, build_agent, print_progress, print_result
from tools.calculator import create_calculator
from tools.document_qa import create_document_tools
from tools.tavily_search import TavilySearch, create_tavily_search
from utils.config import Settings
from utils.prompts import load_tool_descriptions

RISK_QUERY, MARGIN_QUERY = TEST_QUERIES
PE_QUERY = "How does Apple's P/E ratio compare to Microsoft?"
MICROSOFT = {"results": [{"url": "https://www.microsoft.com/investor", "title": "Results",
                          "content": "Gross margin percentage was 68%."}]}


class FakeTavily:
    def search(self, query, **options):
        return MICROSOFT


class ScriptedModel:
    """Plays back prepared replies and records what the agent sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def generate(self, contents, config):
        self.requests.append((list(contents), config))
        reply = self.replies.pop(0)
        if callable(reply):
            reply = reply(tool_results(contents))
        parts = [types.Part(text=reply)] if isinstance(reply, str) else [
            types.Part(function_call=types.FunctionCall(id=f"c{i}", name=name, args=args))
            for i, (name, args) in enumerate(reply)]
        content = types.Content(role="model", parts=parts)
        return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def tool_results(contents):
    return [p.function_response.response for c in contents for p in c.parts or [] if p.function_response]


def source_with(results, text):
    """Id of a returned source containing the text, as the model would cite it."""
    return next(s["id"] for r in results for s in r.get("sources", []) if text in s["content"])


def plan(*steps, tools=()):
    return json.dumps({"steps": steps, "tools": tools})


def make_agent(index, model, tavily=None, **options):
    text = load_tool_descriptions()
    tools = [*create_document_tools(index, text),
             create_tavily_search(TavilySearch("", tavily), text), create_calculator(text)]
    return FinancialResearchAgent(model, tools, **options)


# The two required queries, offline

def test_query_1_document_only(index):
    def final(results):
        assert results[-1]["result"] == pytest.approx(9.557592)
        risk, rd = source_with(results, "global and regional economic"), source_with(results, "45,765")
        return f"The first risk is economic conditions [{risk}]. R&D was 9.56% of net sales [{rd}]."

    model = ScriptedModel(
        plan("List the risk factors", "Find R&D and net sales", "Calculate the share"),
        [("document_outline", {"section": "Item 1A"}),
         ("document_qa", {"query": "research and development expense total net sales"})],
        [("calculate", {"expression": "45765 / 478834 * 100"})],
        final)
    messages = []
    result = make_agent(index, model, notify=messages.append).ask(RISK_QUERY)

    assert [c.name for c in result.tool_calls] == ["document_outline", "document_qa", "calculate"]
    assert "To answer this, I will:\n1. List the risk factors" in messages[0]
    assert any("[Tool: Document QA" in m for m in messages)
    assert "9.56%" in result.answer and "[10-K, Item 1A" in result.answer and "p. 6]" in result.answer
    assert len(result.sources) == 2


def test_query_2_document_and_web(index):
    def final(results):
        return (f"Apple's margin was 48.8% [{source_with(results, '48.8%')}] and Microsoft's 68% "
                f"[{source_with(results, '68%')}]. Apple cites competition "
                f"[{source_with(results, 'gross margins vary significantly')}].")

    model = ScriptedModel(
        plan("Search the 10-K", "Search the web"),
        [("document_qa", {"query": "gross margin percentage", "section": "Item 7"}),
         ("document_qa", {"query": "gross margins volatility and downward pressure factors"}),
         ("tavily_search", {"query": "Microsoft gross margin"})],
        final)
    result = make_agent(index, model, FakeTavily()).ask(MARGIN_QUERY)

    assert {c.name for c in result.tool_calls} == {"document_qa", "tavily_search"}
    assert "[10-K, Item 7, Gross Margin, p. 27]" in result.answer
    assert "[Web: microsoft.com]" in result.answer


# How the loop copes with trouble

def test_tool_failure_reaches_the_model_and_the_answer_continues(index):
    def final(results):
        assert "TAVILY_API_KEY" in results[0]["error"]
        return "I could not get the current price because web search is unavailable."

    model = ScriptedModel(plan("Search the web"), [("tavily_search", {"query": "AAPL price"})], final)
    result = make_agent(index, model).ask("What is Apple's stock price?")
    assert result.tool_calls[0].error and "could not get" in result.answer


@pytest.mark.parametrize("call", [("missing_tool", {}), ("calculate", {}), ("calculate", {"expression": 5}),
                                  ("calculate", {"expression": "1", "extra": "x"})])
def test_invalid_calls_are_reported_not_raised(index, call):
    model = ScriptedModel(plan("x"), [call], "Not available.")
    assert make_agent(index, model).ask("?").tool_calls[0].error


def test_invented_citation_is_corrected(index):
    search = [("document_qa", {"query": "gross margin"})]
    model = ScriptedModel(plan("x"), search, "It was 48.8% [S99].", "It was 48.8% [S1].")
    result = make_agent(index, model).ask("Gross margin?")
    assert "S99" in model.requests[-1][0][-1].parts[0].text
    assert "[10-K" in result.answer and len(result.sources) == 1


def test_answer_without_real_citations_is_flagged(index):
    # The model sometimes types a citation itself instead of using a source id.
    search = [("document_qa", {"query": "gross margin"})]
    typed = "It was 48.8% [Web: example.com]."
    result = make_agent(index, ScriptedModel(plan("x"), search, typed, typed)).ask("Gross margin?")
    assert "Caution: this answer cites none" in result.answer and not result.sources


@pytest.mark.parametrize("tools, label", [
    (["document_outline", "document_qa", "calculate"], "(Just use Document QA)\n"),
    (["tavily_search"], "(Just use Tavily)\n"),
    (["document_qa", "tavily_search", "calculate"], "(Use Document QA + Tavily)\n"),
    ([], ""),
])
def test_tool_choice_is_shown_before_the_plan(index, tools, label):
    messages = []
    make_agent(index, ScriptedModel(plan("x", tools=tools), "Hello."), notify=messages.append).ask("Hi")
    assert messages[0] == f"[Bonus 3: Planning Step]\n{label}To answer this, I will:\n1. x"


def test_bonus_features_are_shown_when_used(index, capsys):
    final = lambda results: f"R&D was $45,765 million [{source_with(results, '45,765')}]."  # noqa: E731
    model = ScriptedModel(plan("x"), [("document_qa", {"query": "research and development expense"})], final)
    messages = []
    result = make_agent(index, model, notify=messages.append).ask("R&D?")
    assert any(m.startswith("[Bonus 1: Structured Table Extraction") for m in messages)
    assert "Bonus" not in json.dumps(tool_results(model.requests[-1][0]))   # display only
    print_result(result)
    shown = capsys.readouterr().out
    assert shown.startswith("\n─── Answer ───") and "[Bonus 2: Page-Level Citations" in shown


def test_no_bonus_label_for_a_web_only_answer(index, capsys):
    final = lambda results: f"It was 68% [{source_with(results, '68%')}]."  # noqa: E731
    model = ScriptedModel(plan("x"), [("tavily_search", {"query": "Microsoft gross margin"})], final)
    messages = []
    print_result(make_agent(index, model, FakeTavily(), notify=messages.append).ask("Microsoft?"))
    assert "Bonus" not in capsys.readouterr().out and "Bonus" not in "".join(messages[1:])


def test_followed_reference_is_shown(index):
    chunk = next(c for c in index.chunks if any(r.startswith("Note") for r in c.references))
    tool = create_document_tools(index, load_tool_descriptions())[0]
    result = tool.run(query=chunk.text[:200], section=chunk.location.section)
    followed = {s.details["followed_reference"] for s in result.sources if "followed_reference" in s.details}
    shown = [note for note in result.notes if note.startswith("[Bonus 4:")]
    assert followed and len(shown) == len(followed)


def test_progress_is_styled_only_on_a_terminal(monkeypatch, capsys):
    message = "(Just use Tavily)\nTo answer this, I will:\n1. x"
    monkeypatch.delenv("NO_COLOR", raising=False)
    print_progress(message)
    assert capsys.readouterr().out == message + "\n"
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    print_progress(message)
    assert capsys.readouterr().out.startswith(
        "\033[1;36m(Just use Tavily)\033[0m\n\033[2;3mTo answer this, I will:\033[0m\n")
    print_progress("[Bonus 3: Planning Step]\nx")
    assert capsys.readouterr().out == "\033[1;33m[Bonus 3: Planning Step]\033[0m\n\033[2;3mx\033[0m\n"


def test_planner_sees_the_tool_choice_examples(index):
    model = ScriptedModel(plan("x"), "Hello.")
    make_agent(index, model).ask("Hi")
    instruction = model.requests[0][1].system_instruction
    assert "How does Apple's P/E ratio compare" in instruction and "{{" not in instruction


def test_invented_figure_is_corrected_or_flagged(index):
    search = [("document_qa", {"query": "research and development expense total net sales"})]
    tag = lambda results: source_with(results, "478,834")  # noqa: E731
    wrong, right = (lambda r: f"Sales were $478,755 million [{tag(r)}]."), (lambda r: f"Sales were $478,834 million [{tag(r)}].")

    fixed = make_agent(index, ScriptedModel(plan("x"), search, wrong, right)).ask("Sales?")
    assert "478,834" in fixed.answer and "Caution" not in fixed.answer
    flagged = make_agent(index, ScriptedModel(plan("x"), search, wrong, wrong)).ask("Sales?")
    assert "Caution" in flagged.answer and "478,755." in flagged.answer


def test_correction_may_use_the_calculator(index):
    search = [("document_qa", {"query": "research and development expense total net sales"})]
    answer = lambda results: f"The share was 9.56% [{source_with(results, '478,834')}]."  # noqa: E731
    model = ScriptedModel(plan("x"), search, answer, [("calculate", {"expression": "45765 / 478834 * 100"})], answer)
    result = make_agent(index, model).ask("R&D share?")
    assert "Caution" not in result.answer and result.tool_calls[-1].name == "calculate"


def test_calculator_refuses_figures_no_tool_returned(index):
    search = [("document_qa", {"query": "research and development expense total net sales"})]
    model = ScriptedModel(plan("x"), search, [("calculate", {"expression": "45765 / 478000 * 100"})],
                          [("calculate", {"expression": "45765 / 478834 * 100"})], "Not cited.", "Done [S1].")
    result = make_agent(index, model).ask("R&D share?")
    errors = [c.error for c in result.tool_calls if c.name == "calculate"]
    assert "478000 is in no result" in errors[0] and not errors[1]


def test_uncited_list_is_corrected(index):
    search = [("document_qa", {"query": "gross margin"})]
    model = ScriptedModel(plan("x"), search, "Margin [S1].\nReasons:\n- costs", "Reasons:\n- costs [S1]")
    assert "costs [10-K" in make_agent(index, model).ask("Why?").answer


def test_step_limit_forces_an_answer(index):
    search = [("document_qa", {"query": "gross margin"})]
    model = ScriptedModel(plan("x"), search, search, "Partial answer [S1].")
    result = make_agent(index, model, max_steps=2).ask("?")
    assert result.answer.startswith("Partial answer")
    assert model.requests[-1][1].tool_config.function_calling_config.mode == "NONE"


def test_bad_plan_does_not_block_the_answer(index):
    result = make_agent(index, ScriptedModel("not json", "Hello.")).ask("Hi")
    assert result.plan == [] and result.answer == "Hello."


def test_follow_up_questions_see_the_previous_answer(index):
    model = ScriptedModel(plan("x"), "First answer.", plan("x"), "Second answer.")
    agent = make_agent(index, model)
    agent.ask("First?")
    agent.ask("Second?")
    sent = [p.text for c in model.requests[-1][0] for p in c.parts]
    assert sent[:2] == ["First?", "First answer."]


# The two required queries and the assignment's P/E example, live

needs_live = pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")


@pytest.fixture(scope="module")
def live_agent():
    return build_agent(Settings.from_env())


@pytest.mark.live
@needs_live
def test_live_query_1(live_agent):
    result = live_agent.ask(RISK_QUERY)
    print_result(result)
    names = [c.name for c in result.tool_calls]
    assert "document_qa" in names and "tavily_search" not in names
    assert "9.56%" in result.answer
    places = [result.answer.lower().find(risk) for risk in ("economic conditions", "political events", "highly competitive")]
    assert -1 not in places and places == sorted(places)
    assert any("Item 1A" in s.citation for s in result.sources)


@pytest.mark.live
@needs_live
def test_live_query_2(live_agent):
    result = live_agent.ask(MARGIN_QUERY)
    print_result(result)
    assert {"document_qa", "tavily_search"} <= {c.name for c in result.tool_calls}
    assert "48.8" in result.answer and "Microsoft" in result.answer
    assert re.search(r"\b6[6-9](\.\d+)?%", result.answer)   # Microsoft was at 67-69% throughout 2026
    assert any(s.citation.startswith("Web:") for s in result.sources)
    assert any(s.citation.startswith("10-K") for s in result.sources)


@pytest.mark.live
@needs_live
def test_live_pe_comparison_uses_both_tools(live_agent):
    result = live_agent.ask(PE_QUERY)
    print_result(result)
    assert {"document_qa", "tavily_search", "calculate"} <= {c.name for c in result.tool_calls}
    assert any(s.citation.startswith("Web:") for s in result.sources)
    assert any(s.citation.startswith("10-K") for s in result.sources)
