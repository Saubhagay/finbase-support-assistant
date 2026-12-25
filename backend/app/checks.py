"""Checks on a generated answer that do not depend on the model's judgement."""

import re

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\s*\d+[.)]\s", re.MULTILINE)
_SECTION = re.compile(r"\bSection \d+(?:\.\d+)?", re.IGNORECASE)


def figures(text: str) -> set[float]:
    """Numbers in the text by value, so 3% equals 3.0% and 1,00,000 equals 100000."""
    text = _SECTION.sub("", _LIST_MARKER.sub("", text))
    return {float(n.replace(",", "")) for n in _NUMBER.findall(text)}


def unsupported_figures(answer: str, context: str, question: str) -> list[float]:
    """Figures in the answer found neither in the passages nor in the question.

    The question counts because an answer may repeat the customer's own number
    ("closing after 18 months").
    """
    return sorted(figures(answer) - figures(context) - figures(question))
