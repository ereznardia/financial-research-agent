"""Main agent logic: plan, call tools until there is enough evidence, answer.

This is a plain function-calling loop. Gemini decides which tool to call; this
module runs it, returns the result, and checks the final answer's citations.
"""

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol

from google.genai import types

from tools.base import Source, Tool, ToolError, ToolResult
from utils.citations import SourceRegistry, uncited_items
from utils.llm import LLMError, ModelSwitched
from utils.number_check import unknown_inputs, unsupported_figures
from utils.prompts import load_prompt

logger = logging.getLogger(__name__)

_HISTORY_TURNS = 3
_CORRECTION_STEPS = 3
_DOCUMENT_TOOLS = {"document_qa", "document_outline"}
_WEB_TOOLS = {"tavily_search"}
DOCUMENT_ONLY = "(Just use Document QA)"
WEB_ONLY = "(Just use Tavily)"
DOCUMENT_AND_WEB = "(Use Document QA + Tavily)"


class ModelClient(Protocol):
    """The part of GeminiClient the agent needs (tests pass in a fake)."""

    def generate(self, contents: list[types.Content],
                 config: types.GenerateContentConfig) -> types.GenerateContentResponse: ...


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]
    error: str = ""


@dataclass
class AgentResult:
    """An answer and the trail that led to it."""

    answer: str = ""
    plan: list[str] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)   # only the cited ones


class FinancialResearchAgent:
    """Answers questions with the registered tools."""

    def __init__(self, client: ModelClient, tools: list[Tool], max_steps: int = 8,
                 notify: Callable[[str], None] = lambda message: None) -> None:
        self._client = client
        self._tools = {tool.name: tool for tool in tools}
        self._max_steps = max_steps
        self._notify = notify
        self._history: list[tuple[str, str]] = []
        self._declarations = [types.Tool(function_declarations=[
            types.FunctionDeclaration(name=t.name, description=t.description,
                                      parameters_json_schema=t.parameters)
            for t in tools])]

    def ask(self, question: str) -> AgentResult:
        """Answer one question. Raises LLMError if Gemini is unavailable."""
        try:
            result = self._answer(question)
        except ModelSwitched:
            self._notify("[Starting this question again with the backup model]")
            result = self._answer(question)
        self._history.append((question, result.answer))
        return result

    def _answer(self, question: str) -> AgentResult:
        result = AgentResult()
        registry = SourceRegistry()
        contents = self._history_contents()

        result.plan, planned_tools = self._make_plan([*contents, _user_text(question)])
        if result.plan:
            steps = "\n".join(f"{i}. {step}" for i, step in enumerate(result.plan, 1))
            choice = _tool_choice(planned_tools)
            self._notify("[Bonus 3: Planning Step]\n" + (f"{choice}\n" if choice else "") + f"To answer this, I will:\n{steps}")
            question_with_plan = f"{question}\n\n<plan>\n{steps}\n</plan>"
        else:
            question_with_plan = question
        contents.append(_user_text(question_with_plan))

        # Figures the user or an earlier answer mentioned may be repeated.
        background = [question, *(text for turn in self._history[-_HISTORY_TURNS:] for text in turn)]
        draft = self._run_loop(contents, background, registry, result, self._max_steps)
        draft = self._check_answer(draft, contents, background, registry, result)
        result.answer = registry.render(draft)
        if figures := unsupported_figures(draft, _known_figures(contents, background)):
            result.answer += ("\n\nCaution: these figures could not be matched to a source, so check "
                              f"them before use: {', '.join(figures)}.")
        result.sources = registry.cited(draft)
        if len(registry) and not result.sources:
            result.answer += ("\n\nCaution: this answer cites none of the sources that were retrieved, "
                              "so check it before use.")
        return result

    def _history_contents(self) -> list[types.Content]:
        contents = []
        for question, answer in self._history[-_HISTORY_TURNS:]:
            contents += [_user_text(question),
                         types.Content(role="model", parts=[types.Part(text=answer)])]
        return contents

    def _make_plan(self, contents: list[types.Content]) -> tuple[list[str], set[str]]:
        """Ask for a short plan first: its steps and the names of the tools they use.

        A missing plan never blocks the answer.
        """
        descriptions = "\n".join(f"- {t.name}: {t.description}" for t in self._tools.values())
        config = types.GenerateContentConfig(
            system_instruction=load_prompt(
                "planning_prompt", today=date.today().isoformat(), tools=descriptions,
                examples=load_prompt("examples")),
            response_mime_type="application/json",
            response_json_schema=_plan_schema(list(self._tools)),
        )
        response = self._client.generate(contents, config)
        try:
            plan = json.loads(_text(response))
            return [str(step) for step in plan["steps"]], {str(name) for name in plan.get("tools") or []}
        except (ValueError, KeyError, TypeError):
            logger.warning("The model returned no usable plan; continuing without one")
            return [], set()

    def _run_loop(self, contents: list[types.Content], background: list[str],
                  registry: SourceRegistry, result: AgentResult, max_steps: int) -> str:
        """Alternate between the model and the tools until it answers in text."""
        for _ in range(max_steps):
            response = self._client.generate(contents, self._config(allow_tools=True))
            calls = response.function_calls or []
            if not calls:
                if text := _text(response):
                    return text
                logger.warning("The model returned an empty reply; asking again")
                continue
            # The model's turn goes back unchanged: it carries thought signatures
            # that Gemini needs to continue its reasoning.
            contents.append(response.candidates[0].content)
            # Figures the tools may use; checked for tools with needs_known_numbers (the calculator).
            known_figures = _known_figures(contents, background)
            contents.append(types.Content(role="user", parts=[
                self._answer_call(call, known_figures, registry, result) for call in calls]))

        contents.append(_user_text(load_prompt("step_limit")))
        response = self._client.generate(contents, self._config(allow_tools=False))
        if text := _text(response):
            return text
        raise LLMError("Gemini returned no answer. Try rephrasing the question.")

    def _config(self, allow_tools: bool) -> types.GenerateContentConfig:
        mode = types.FunctionCallingConfigMode.AUTO if allow_tools else types.FunctionCallingConfigMode.NONE
        return types.GenerateContentConfig(
            system_instruction=load_prompt(
                "system_prompt", today=date.today().isoformat(), examples=load_prompt("examples")),
            tools=self._declarations,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode=mode)),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def _answer_call(self, call: types.FunctionCall, known_figures: list[str],
                     registry: SourceRegistry, result: AgentResult) -> types.Part:
        """Run one requested tool. Failures are reported to the model, not raised."""
        name, args = call.name or "", dict(call.args or {})
        error = ""
        try:
            found = self._run_tool(name, args, known_figures)
            payload = _to_payload(found, registry)
            for note in found.notes:
                self._notify(note)
        except ToolError as problem:
            error = str(problem)
            payload = {"error": error}
            self._notify(f"[Tool problem: {error}]")
        result.tool_calls.append(ToolCall(name, args, error))
        return types.Part(function_response=types.FunctionResponse(
            id=call.id, name=name, response=payload))

    def _run_tool(self, name: str, args: dict[str, Any], known_figures: list[str]) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f'There is no tool named "{name}".')
        properties = tool.parameters["properties"]
        missing = [p for p in tool.parameters["required"] if p not in args]
        if missing or not set(args) <= set(properties) or not all(
                isinstance(value, str) for value in args.values()):
            raise ToolError(f"{name} accepts text arguments {list(properties)} and "
                            f"requires {tool.parameters['required']}.")
        self._notify(f"[Tool: {tool.describe_call(args)}]")
        if tool.needs_known_numbers and (unknown := unknown_inputs(" ".join(args.values()), known_figures)):
            raise ToolError(f"{', '.join(unknown)} is in no result so far. "
                            "If you converted a unit or rounded, use the printed digits and put all "
                            "inputs in the same unit, for example 64.0 / 78.678 for $64.0 billion and "
                            "$78,678 million. Otherwise look the figure up first.")
        try:
            return tool.run(**args)
        except (ToolError, LLMError) as problem:
            raise ToolError(str(problem)) from problem
        except Exception as problem:
            logger.exception("Tool %s crashed", name)
            raise ToolError(f"{name} failed unexpectedly.") from problem

    def _check_answer(self, draft: str, contents: list[types.Content], background: list[str],
                      registry: SourceRegistry, result: AgentResult) -> str:
        """Give the model one chance to fix unsupported figures or citations.

        It may use the tools again, for example to calculate a percentage it
        had worked out in its head.
        """
        problems = []
        if figures := unsupported_figures(draft, _known_figures(contents, background)):
            problems.append(f"These figures are in no tool result: {', '.join(figures)}. "
                            "If you worked one out yourself, use calculate. Otherwise look it up, "
                            "use the figure from the results, or leave it out.")
        if unknown := registry.unknown_tags(draft):
            problems.append(f"These cited sources do not exist: {', '.join(unknown)}.")
        elif len(registry) and not registry.cited(draft):
            problems.append("The answer cites no sources.")
        elif len(registry) and (items := uncited_items(draft)):
            problems.append(f"{len(items)} list items have no citation, starting with: {items[0]}")
        if not problems:
            return draft
        problem = " ".join(problems)
        logger.info("Asking for a corrected answer: %s", problem)
        contents += [types.Content(role="model", parts=[types.Part(text=draft)]),
                     _user_text(load_prompt("fix_answer", problem=problem))]
        try:
            return self._run_loop(contents, background, registry, result, _CORRECTION_STEPS)
        except LLMError as error:
            logger.warning("Could not correct the answer: %s", error)
            return draft


def _plan_schema(tool_names: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "steps": {"type": "array", "items": {"type": "string"}},
            "tools": {"type": "array", "items": {"type": "string", "enum": tool_names}},
        },
        "required": ["steps", "tools"],
    }


def _tool_choice(tools: set[str]) -> str:
    """Say which of the two sources a plan uses, or "" if it uses neither."""
    document, web = bool(tools & _DOCUMENT_TOOLS), bool(tools & _WEB_TOOLS)
    if document and web:
        return DOCUMENT_AND_WEB
    if document:
        return DOCUMENT_ONLY
    return WEB_ONLY if web else ""


def _known_figures(contents: list[types.Content], background: list[str]) -> list[str]:
    """Text that figures may come from: tool results, the question and recent answers.

    Used to check calculator inputs and the figures in the final answer.
    """
    known = list(background)
    for part in (p for c in contents for p in c.parts or [] if p.function_response):
        response = part.function_response.response or {}
        # Expressions and error messages repeat numbers that the model wrote itself.
        known.append(json.dumps(
            {k: v for k, v in response.items() if k not in ("expression", "error")}))
    return known


def _user_text(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def _text(response: types.GenerateContentResponse) -> str:
    """The reply's visible text, without the model's thoughts."""
    if not response.candidates or not response.candidates[0].content:
        return ""
    parts = response.candidates[0].content.parts or []
    return "".join(p.text for p in parts if p.text and not p.thought).strip()


def _to_payload(result: ToolResult, registry: SourceRegistry) -> dict[str, Any]:
    payload = dict(result.data)
    if result.sources:
        payload["sources"] = [
            {"id": registry.add(s), "citation": s.citation, **s.details, "content": s.content}
            for s in result.sources]
    return payload
