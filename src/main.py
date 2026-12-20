"""Command-line entry point."""

import argparse
import logging
import os
import sys

from agent import DOCUMENT_AND_WEB, DOCUMENT_ONLY, WEB_ONLY, AgentResult, FinancialResearchAgent
from tools.calculator import create_calculator
from tools.document_qa import create_document_tools
from tools.tavily_search import TavilySearch, create_tavily_search
from utils.chunker import build_chunks
from utils.citations import combined_sources
from utils.config import ConfigError, Settings
from utils.filing_parser import parse_filing
from utils.index import Embedder, FilingIndex, GeminiEmbedder, LocalEmbedder
from utils.llm import GeminiClient, LLMError
from utils.prompts import load_tool_descriptions

_CYAN, _YELLOW = "\033[1;36m", "\033[1;33m"   # bold
_FAINT, _FAINT_ITALIC, _RESET = "\033[2m", "\033[2;3m", "\033[0m"
_ANSWER_RULE = "─── Answer " + "─" * 49

TEST_QUERIES = [
    "What are Apple's top 3 risk factors mentioned in their latest 10-K, and what percentage "
    "of total revenue did they spend on R&D?",
    "How does Apple's gross margin compare to Microsoft's current gross margin, and what reasons "
    "does Apple cite in their 10-K for any margin pressure?",
]


def build_agent(settings: Settings) -> FinancialResearchAgent:
    """Connect the settings, index, tools and model."""
    client = GeminiClient(settings.gemini_api_key, settings.gemini_model, settings.embedding_model,
                          settings.fallback_model)
    embedder: Embedder = (LocalEmbedder() if settings.embedding_provider == "local"
                          else GeminiEmbedder(client, settings.embedding_model))
    chunks = build_chunks(parse_filing(settings.filing_path), settings.chunk_max_tokens)
    index = FilingIndex(chunks, embedder, settings.index_dir)
    text = load_tool_descriptions()
    tools = [
        *create_document_tools(index, text),
        create_tavily_search(TavilySearch(settings.tavily_api_key), text),
        create_calculator(text),
    ]
    return FinancialResearchAgent(client, tools, settings.max_steps,
                                  notify=print_progress)


def _styled(text: str, style: str) -> str:
    """Add a style on a terminal. Files and pipes get plain text."""
    if not text or not sys.stdout.isatty() or os.getenv("NO_COLOR"):
        return text
    return f"{style}{text}{_RESET}"


def print_progress(message: str) -> None:
    """Print the plan and tool calls faintly, so that the answer stands out.

    The tool choice is cyan and the bonus features are yellow.
    """
    for line in message.splitlines():
        if line in (DOCUMENT_ONLY, WEB_ONLY, DOCUMENT_AND_WEB):
            style = _CYAN
        elif line.startswith("[Bonus "):
            style = _YELLOW
        else:
            style = _FAINT_ITALIC
        print(_styled(line, style), flush=True)


def print_result(result: AgentResult) -> None:
    print(f"\n{_styled(_ANSWER_RULE, _FAINT)}\n\n{result.answer}\n")
    if result.sources:
        if any(s.citation.startswith("10-K") for s in result.sources):
            print_progress("[Bonus 2: Page-Level Citations - page numbers and links into the 10-K]")
        print("Sources:")
        for citation, url in combined_sources(result.sources):
            print(f"- {citation}\n  {url}")
        print()


def answer(agent: FinancialResearchAgent, question: str) -> bool:
    print("[Agent processing...]", flush=True)
    try:
        print_result(agent.ask(question))
        return True
    except LLMError as error:
        print(f"Error: {error}", file=sys.stderr)
    except Exception:
        logging.getLogger("agent").exception("Unexpected problem")
        print("Error: something went wrong with this question. Try again.", file=sys.stderr)
    return False


def chat(agent: FinancialResearchAgent) -> None:
    print('Ask about Apple\'s 10-K or current market data. Type "exit" to quit.')
    while True:
        try:
            question = input("> ").strip()
        except EOFError:
            print()
            return
        if question.lower() in ("exit", "quit"):
            return
        if question:
            answer(agent, question)


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask questions about Apple's 10-K filing.")
    parser.add_argument("question", nargs="?", help="ask one question and exit")
    parser.add_argument("--test-queries", action="store_true", help="run the two assignment queries")
    parser.add_argument("--verbose", action="store_true", help="show detailed logs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    for name in ("agent", "tools", "utils"):
        logging.getLogger(name).setLevel(logging.DEBUG if args.verbose else logging.WARNING)

    try:
        settings = Settings.from_env()
        print("Loading the 10-K (the first run also builds the search index)...", flush=True)
        agent = build_agent(settings)
    except FileNotFoundError as error:
        print(f"Error: file not found: {error.filename}", file=sys.stderr)
        return 1
    except (ConfigError, LLMError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    questions = TEST_QUERIES if args.test_queries else [args.question] if args.question else []
    if not questions:
        chat(agent)
        return 0
    succeeded = True
    for question in questions:
        print(f"\n> {question}")
        succeeded = answer(agent, question) and succeeded
    return 0 if succeeded else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        sys.exit(130)
