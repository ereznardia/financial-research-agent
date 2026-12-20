"""Check that the figures in an answer really come from the tools.

A language model can misremember a digit and still attach a valid citation.
Comparing every figure with the tool results catches that without another
model call. It proves a number was retrieved, not that it is used correctly.
"""

import re
from collections.abc import Iterable

_NUMBER = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
# Figures worth checking: money, percentages, decimals and thousands. Years,
# list numbers and "Item 7" are left alone.
_FIGURE = re.compile(
    r"\$\s?(?P<money>[\d,]*\d(?:\.\d+)?)"
    r"|(?P<percent>[\d,]*\d(?:\.\d+)?)\s?(?:%|percent)"
    r"|(?<![\w.,])(?P<plain>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)(?![\w])")
_SCALES = (1, 1_000, 1_000_000, 1_000_000_000)   # "478,834" million is "478.8" billion

# "$64.0 billion" in a sentence is 64,000 in a table that is in millions.
_WORDED = re.compile(rf"({_NUMBER.pattern})[\s-]*(million|billion|trillion)\b", re.IGNORECASE)
_WORDS = {"million": 10 ** 6, "billion": 10 ** 9, "trillion": 10 ** 12}


def _value(text: str) -> float:
    return float(text.replace(",", ""))


def _is_supported(figure: str, evidence: set[float]) -> bool:
    """True if the figure equals a known number, allowing for rounding and units."""
    value = _value(figure)
    decimals = len(figure.partition(".")[2])
    tolerance = 0.5 * 10 ** -decimals + 1e-9
    if value in evidence:
        return True
    # A large whole number must match exactly; being one off is an error.
    if not decimals and value >= 1_000:
        return False
    return any(abs(known / scale - value) <= tolerance for known in evidence for scale in _SCALES)


def _known_values(evidence_texts: Iterable[str]) -> set[float]:
    known = set()
    for text in evidence_texts:
        known.update(_value(n) for n in _NUMBER.findall(text))
        for number, word in _WORDED.findall(text):
            amount = _value(number) * _WORDS[word.lower()]
            # Rounding removes float noise, so that whole numbers still match exactly.
            known.update(round(amount / scale, 6) for scale in _SCALES)
    return known


def unsupported_figures(answer: str, evidence_texts: Iterable[str]) -> list[str]:
    """Figures in the answer that no evidence contains."""
    evidence = _known_values(evidence_texts)
    figures = [next(g for g in match.groups() if g) for match in _FIGURE.finditer(answer)]
    return [f for f in dict.fromkeys(figures) if not _is_supported(f, evidence)]


def unknown_inputs(expression: str, evidence_texts: Iterable[str]) -> list[str]:
    """Numbers in a calculation that no evidence contains. Constants such as 100 are fine."""
    evidence = _known_values(evidence_texts)
    inputs = [n for n in _NUMBER.findall(expression)
              if "." in n or (len(n) >= 4 and n.strip("0") != "1")]
    return [n for n in dict.fromkeys(inputs) if not _is_supported(n, evidence)]
