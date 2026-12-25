"""Turn a FinBase PDF into an ordered list of blocks (headings, text, tables).

The PDFs use a consistent type scale, so headings are detected from font size
rather than by guessing from the text.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

SECTION_SIZE = 12.0
SUBHEADING_SIZE = 10.0

# The rupee sign is drawn with a symbol font and extracts as a capital "I".
# In body text we can see the font; in table cells we only get the string.
RUPEE_FONT = "ZapfDingbats"
_RUPEE_IN_CELL = re.compile(r"(?<![A-Za-z0-9])I(?=\d)")


@dataclass
class Block:
    kind: str  # "section" | "subheading" | "text" | "bullet" | "table"
    page: int
    text: str = ""
    rows: list[list[str]] = field(default_factory=list)  # first row is the header


def clean(text: str) -> str:
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def clean_cell(text: str | None) -> str:
    return clean(_RUPEE_IN_CELL.sub("₹", text or ""))


def _line_text(line: dict) -> str:
    return "".join(
        "₹" if RUPEE_FONT in span["font"] and span["text"].strip() == "I" else span["text"]
        for span in line["spans"]
    )


def _page_blocks(page: pymupdf.Page) -> list[Block]:
    number = page.number + 1
    placed: list[tuple[float, Block]] = []

    # Every table here has ruled lines. The scan is slow, so skip pages without any.
    tables = page.find_tables().tables if page.get_drawings() else []
    for table in tables:
        rows = [[clean_cell(cell) for cell in row] for row in table.extract()]
        placed.append((table.bbox[1], Block("table", number, rows=rows)))
    areas = [pymupdf.Rect(t.bbox) for t in tables]

    for raw in page.get_text("dict")["blocks"]:
        lines = []
        for line in raw.get("lines", []):
            box = pymupdf.Rect(line["bbox"])
            if not any((box.tl + box.br) / 2 in area for area in areas):
                lines.append(line)
        text = clean(" ".join(_line_text(line) for line in lines))
        if not text:
            continue

        size = round(lines[0]["spans"][0]["size"], 1)
        if size == SECTION_SIZE:
            kind = "section"
        elif text.startswith("•"):
            kind, text = "bullet", text.lstrip("• ")
        elif size == SUBHEADING_SIZE:
            kind = "subheading"
        else:
            kind = "text"
        placed.append((lines[0]["bbox"][1], Block(kind, number, text)))

    return [block for _, block in sorted(placed, key=lambda item: item[0])]


def load_blocks(path: Path) -> list[Block]:
    blocks: list[Block] = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            on_page = _page_blocks(page)
            if blocks and on_page and _continues(blocks[-1], on_page[0]):
                _merge(blocks[-1], on_page.pop(0))
            blocks += on_page
    return blocks


def _continues(last: Block, first: Block) -> bool:
    """Was `last` cut in two by a page break, with `first` as the rest of it?"""
    if last.kind == first.kind == "table":
        return len(last.rows[0]) == len(first.rows[0])
    return (
        first.kind == "text"
        and last.kind in ("text", "bullet")
        and not last.text.endswith((".", ":", "?", ")"))
    )


def _merge(last: Block, rest: Block) -> None:
    if last.kind == "table":
        last.rows += [row for row in rest.rows if row != last.rows[0]]
    else:
        last.text = f"{last.text} {rest.text}"
