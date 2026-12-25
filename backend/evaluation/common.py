import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parent))
sys.stdout.reconfigure(encoding="utf-8")

from app.chunker import Chunk  # noqa: E402


def load_questions() -> list[dict]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))


def section_key(chunk: Chunk) -> str:
    """"5:6.2" for Section 6.2 of sample_5.pdf, the form used in questions.json."""
    number = re.match(r"Section ([\d.]+)", chunk.section)
    return f"{chunk.source[7]}:{number[1] if number else chunk.section}"


def markdown_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)
