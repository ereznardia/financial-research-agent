"""Load prompts from the prompts/ directory."""

import re

from utils.config import PROMPTS_DIR


def load_prompt(name: str, **values: str) -> str:
    """Read prompts/<name>.txt and fill in its {{placeholders}}."""
    text = (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8").strip()
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def load_tool_descriptions() -> dict[str, str]:
    """Split tool_descriptions.txt into one entry per [name] header.

    "[document_qa]" describes the tool and "[document_qa.query]" a parameter.
    """
    parts = re.split(r"^\[([\w.]+)\]\s*$", load_prompt("tool_descriptions"), flags=re.MULTILINE)
    return {name: " ".join(body.split()) for name, body in zip(parts[1::2], parts[2::2])}
