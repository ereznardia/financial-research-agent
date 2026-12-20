"""What every tool has in common, independent of the LLM provider."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


class ToolError(Exception):
    """A tool failed in a way the agent should know about and can work around."""


@dataclass(frozen=True)
class Source:
    """Something a tool found that the answer may cite."""

    key: str            # identifies the source, so repeats keep the same number
    citation: str       # "10-K, Item 7, Gross Margin, p. 27"
    url: str
    content: str
    details: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolResult:
    sources: list[Source] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)   # shown in the terminal, not sent to the model


@dataclass(frozen=True)
class Tool:
    """A function the model may call, with the schema that describes it."""

    name: str
    description: str
    parameters: dict[str, Any]                     # JSON schema
    run: Callable[..., ToolResult]
    describe_call: Callable[[dict[str, Any]], str]  # one line for the terminal
    needs_known_numbers: bool = False              # refuse figures no tool has returned
