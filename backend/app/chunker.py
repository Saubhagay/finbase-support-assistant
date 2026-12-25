"""Structure-aware chunking and de-duplication.

Every PDF has the same three kinds of content:

* policy   - the numbered sections a customer actually asks about
* faq      - 100 numbered questions, which are 10 distinct ones repeated 10 times
* standards - long runs of near-identical "... Standards N" sections

Chunks never cross a heading. Tables are written out as "column: value" rows so
that a figure is never separated from its label. Repeats are merged into one
chunk that remembers every place it came from.
"""

import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .pdf_loader import Block, load_blocks

DOCUMENTS = {
    "sample_1.pdf": ("Fixed Deposits & Wealth", "fixed_deposits_wealth"),
    "sample_2.pdf": ("Payments & UPI", "payments_upi"),
    "sample_3.pdf": ("Credit Cards", "credit_cards"),
    "sample_4.pdf": ("Savings Accounts", "savings_banking"),
    "sample_5.pdf": ("Personal Loans", "personal_loans"),
    "sample_6.pdf": ("KYC & Security", "kyc_security"),
}

_FAQ = re.compile(r"^Q(\d{3}): (.+?)(?: \([^()]*\d+\))?$")
_CLAUSE_REF = re.compile(r"\s*\[Reference[^\]]*?Clause ([A-Z0-9-]+)\]\.?")
_SECTION_REF = re.compile(r"Section (\d+(?:\.\d+)?)")
_STANDARDS = re.compile(r"Standards \d+$|Extended Operational Protocol \d+$")
# "₹1,00,0": the last group of an amount must have three digits.
_MALFORMED_AMOUNT = re.compile(r"₹[\d,]*,\d{1,2}(?![\d,])")
# How much better another section must match before we overrule the quoted one.
RELINK_RATIO = 1.75
# Running identifiers that differ between otherwise identical copies.
_RUNNING_ID = re.compile(
    r"\b[A-Z]+(?:-[A-Z0-9]+)+\b|\b(?:Clause|Guideline|Protocol|Rule|Standard|Section|Parameter) \d+\.\d+"
)


@dataclass
class Chunk:
    text: str
    kind: str  # "policy" | "faq" | "standards"
    source: str
    document: str
    category: str
    section: str  # "Section 6.2: Foreclosure Charges & Rules"
    page: int
    faq: str = ""  # "Q001"
    clause: str = ""  # "PL-REG-001"
    repeats: int = 1
    note: str = ""  # shown to the user next to the citation
    id: str = field(default="")

    def __post_init__(self) -> None:
        if not self.id:
            key = f"{self.source}|{self.section}|{self.faq}|{self.text}"
            self.id = hashlib.sha1(key.encode()).hexdigest()[:12]

    @property
    def embed_text(self) -> str:
        """Text used for search: headings give short chunks their context."""
        return f"{self.document}. {self.section}.\n{self.text}"

    def metadata(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("text", "id")}


@dataclass
class _Section:
    title: str
    blocks: list[Block]


def _heading(text: str) -> str:
    """Give "4.1 Annual Percentage Rate" the same form as "Section 4: ..."."""
    match = re.match(r"^(\d+\.\d+) (.+)$", text)
    return f"Section {match[1]}: {match[2]}" if match else text


def split_sections(blocks: list[Block]) -> list[_Section]:
    sections: list[_Section] = []
    for block in blocks:
        if block.kind in ("section", "subheading"):
            sections.append(_Section(_heading(block.text), []))
        elif sections:
            sections[-1].blocks.append(block)
    return [s for s in sections if s.blocks and s.title != "Table of Contents"]


def table_lines(rows: list[list[str]]) -> list[str]:
    header, *body = rows
    return [
        "; ".join(f"{name}: {value}" for name, value in zip(header, row) if value)
        for row in body
    ]


def _pieces(blocks: list[Block]) -> list[tuple[int, str]]:
    pieces: list[tuple[int, str]] = []
    for block in blocks:
        if block.kind == "table":
            pieces += [(block.page, line) for line in table_lines(block.rows)]
        else:
            prefix = "- " if block.kind == "bullet" else ""
            pieces.append((block.page, prefix + block.text))
    return pieces


def pack(pieces: list[tuple[int, str]], limit: int) -> list[tuple[int, str]]:
    """Fill chunks up to `limit` characters without cutting through a piece.

    A line that introduces a list ("Zero Liability:") moves with what follows it.
    """
    chunks: list[list[tuple[int, str]]] = [[]]
    size = 0
    for page, text in pieces:
        if chunks[-1] and size + len(text) > limit:
            carried = []
            while len(chunks[-1]) > 1 and chunks[-1][-1][1].endswith(":"):
                carried.insert(0, chunks[-1].pop())
            chunks.append(carried)
            size = sum(len(t) for _, t in carried)
        chunks[-1].append((page, text))
        size += len(text)
    if len(chunks) > 1 and size < limit / 3:
        # A short tail (often a single table row) is better kept with its table.
        tail = chunks.pop()
        chunks[-1] += tail
    return [(c[0][0], "\n".join(t for _, t in c)) for c in chunks if c]


def _faq_chunk(section: _Section, match: re.Match, base: dict) -> Chunk:
    answer, *details = (b.text for b in section.blocks)
    clause = _CLAUSE_REF.search(answer)
    lines = [f"Q: {match[2]}", f"A: {_CLAUSE_REF.sub('', answer).strip()}"]
    lines += [f"- {d}" for d in details]
    return Chunk(
        text="\n".join(lines),
        kind="faq",
        section="",  # filled in by link_faqs
        page=section.blocks[0].page,
        faq=f"Q{match[1]}",
        clause=clause[1] if clause else "",
        **base,
    )


def merge_faqs(faqs: list[Chunk]) -> tuple[list[Chunk], list[str]]:
    """Collapse repeated questions to one chunk each.

    Every FAQ also ends in a few detail lines. Those that never change ("Dispute
    window: ... 30 days") are returned separately; the rest are running codes
    such as PAY-REC-0001 and are dropped.
    """
    groups: dict[str, list[Chunk]] = {}
    details: list[set[str]] = []
    for chunk in faqs:
        question, answer, *rest = chunk.text.split("\n")
        chunk.text = f"{question}\n{answer}"
        groups.setdefault(chunk.text, []).append(chunk)
        details.append(set(rest))

    for copies in groups.values():
        copies[0].repeats = len(copies)
    shared = set.intersection(*details) if details else set()
    return [copies[0] for copies in groups.values()], sorted(shared)


def new_standards_lines(sections: list[_Section]) -> list[tuple[_Section, list[tuple[int, str]]]]:
    """Reduce the "Standards N" sections to the lines that say something new.

    A line is dropped when every word and figure in it already appeared in an
    earlier standards section, ignoring running identifiers. A changed figure
    counts as new, so a real difference between two sections survives.
    """
    seen: set[str] = set()
    result = []
    for section in sections:
        fresh, tokens_here = [], set()
        for page, text in _pieces(section.blocks):
            tokens = set(re.findall(r"[\w.,%₹-]*\w%?", _RUNNING_ID.sub(" ", text)))
            if tokens - seen:
                fresh.append((page, text))
            tokens_here |= tokens
        seen |= tokens_here
        if fresh:
            result.append((section, fresh))
    return result


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower())) - {"finbase", "section", "under"}


def _overlap(faq: Chunk, section_text: str) -> float:
    words = _words(faq.text)
    return len(words & _words(section_text)) / max(len(words), 1)


def link_faqs(faqs: list[Chunk], sections: dict[str, str], directory: str) -> None:
    """Point each FAQ at the policy section that holds its rule.

    FAQs quote section numbers and some are wrong: the loan FAQs send foreclosure
    questions to Section 4.2, which covers processing charges. The quoted section
    is trusted unless another one is a far better match for the wording. FAQs
    that quote no section are cited as the FAQ directory itself.
    """
    # Fee schedules repeat rules stated elsewhere, so they are never the correction.
    clauses = {t: body for t, body in sections.items() if "Master" not in t}

    for faq in faqs:
        quoted = _SECTION_REF.search(faq.text)
        number = quoted[1] if quoted else ""
        # "Section 6" also covers 6.1, 6.2, ...
        named = [t for t in sections if number and re.match(rf"Section {number}[:.]", t)]
        if not named:
            faq.section = directory
            continue
        faq.section = max(named, key=lambda t: _overlap(faq, sections[t]))
        best = max(clauses, key=lambda t: _overlap(faq, clauses[t]))
        if _overlap(faq, clauses[best]) > RELINK_RATIO * _overlap(faq, sections[faq.section]):
            faq.section = best
            faq.note = f"The FAQ text says Section {number}; the rule is in {best.split(':')[0]}."


def strip_quoted_section(text: str) -> str:
    """Remove "Under Section 4.2, ..." openings; citations carry that information."""
    return re.sub(
        r"A: (No\. |Yes\. )?(?:According to|As per|Under) (?:[A-Z][\w ]*? )?Section [\d.]+"
        r"(?: of the [\w ]+? Policy)?, (\w)",
        lambda m: f"A: {m[1] or ''}{m[2].upper()}",
        text,
    )


def chunk_document(path: Path, chunk_size: int) -> list[Chunk]:
    document, category = DOCUMENTS[path.name]
    base = {"source": path.name, "document": document, "category": category}
    sections = split_sections(load_blocks(path))
    chunks: list[Chunk] = []
    faqs: list[Chunk] = []
    standards: list[_Section] = []

    for section in sections:
        if faq := _FAQ.match(section.title):
            faqs.append(_faq_chunk(section, faq, base))
        elif _STANDARDS.search(section.title):
            standards.append(section)
        else:
            for page, text in pack(_pieces(section.blocks), chunk_size):
                chunks.append(Chunk(text, "policy", section=section.title, page=page, **base))

    faqs, shared_details = merge_faqs(faqs)
    bodies = {
        s.title: s.title + "\n" + "\n".join(t for _, t in _pieces(s.blocks))
        for s in sections
        if not _FAQ.match(s.title)
    }
    directory = "Section 23: FAQ Directory"
    link_faqs(faqs, bodies, directory)
    for faq in faqs:
        faq.text = strip_quoted_section(faq.text)
    chunks += faqs
    if shared_details:
        text = "Notes that apply to every FAQ:\n" + "\n".join(shared_details)
        chunks.append(Chunk(text, "standards", section=directory, page=faqs[0].page, **base))

    for section, pieces in new_standards_lines(standards):
        for page, text in pack(pieces, chunk_size):
            chunks.append(Chunk(text, "standards", section=section.title, page=page, **base))

    for chunk in chunks:
        if bad := _MALFORMED_AMOUNT.search(chunk.text):
            chunk.note = f"The PDF prints an amount as {bad[0]}, which looks like a typing error."
    return chunks


def chunk_all(data_dir: Path, chunk_size: int) -> list[Chunk]:
    missing = [name for name in DOCUMENTS if not (data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing knowledge base files: {', '.join(missing)}")
    return [c for name in DOCUMENTS for c in chunk_document(data_dir / name, chunk_size)]
