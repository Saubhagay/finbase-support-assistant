import re

from app.chunker import pack
from app.pdf_loader import Block, _continues, _merge, clean_cell


def find(chunks, source, section, kind="policy"):
    return [
        c for c in chunks
        if c.source == source and c.section.startswith(section) and c.kind == kind
    ]  # fmt: skip


def test_rupee_sign_is_restored_in_text_and_tables(chunks):
    income = find(chunks, "sample_5.pdf", "Section 2.2")[0].text
    assert "₹25,000" in income and "₹35,000" in income
    assert "₹4,999 + GST" in "\n".join(c.text for c in find(chunks, "sample_3.pdf", "Section 21"))
    assert not any(re.search(r"\bI\d", c.text) for c in chunks)


def test_rupee_repair_leaves_other_text_alone():
    assert clean_cell("Max I15,000") == "Max ₹15,000"
    assert clean_cell("ISO 27001, PAY-ERR-401, Tier I") == "ISO 27001, PAY-ERR-401, Tier I"


def test_table_values_stay_with_their_labels(chunks):
    text = "\n".join(c.text for c in find(chunks, "sample_5.pdf", "Section 21"))
    row = next(line for line in text.split("\n") if "(< 24 Months)" in line)
    assert "3.0% of outstanding principal" in row and "18% GST" in row


def test_table_split_by_a_page_break_is_rejoined():
    header, first, second = ["Fee", "Charge"], ["A", "1"], ["B", "2"]
    top = Block("table", 1, rows=[header, first])
    rest = Block("table", 2, rows=[header, second])
    assert _continues(top, rest)
    _merge(top, rest)
    assert top.rows == [header, first, second]


def test_600_faqs_become_60(chunks):
    faqs = [c for c in chunks if c.kind == "faq"]
    assert len(faqs) == 60
    assert sum(c.repeats for c in faqs) == 600


def test_wrong_section_numbers_in_loan_faqs_are_corrected(chunks):
    faqs = {c.faq: c for c in chunks if c.kind == "faq" and c.source == "sample_5.pdf"}
    assert faqs["Q001"].section.startswith("Section 6.2")
    assert "Section 4.2" in faqs["Q001"].note
    # Q010 also quotes Section 4.2, correctly.
    assert faqs["Q010"].section.startswith("Section 4.2")
    assert faqs["Q010"].note == ""
    assert sum("FAQ text says" in c.note for c in chunks) == 4


def test_misprinted_amount_is_kept_and_flagged(chunks):
    fee = next(c for c in chunks if "Loan Cancellation" in c.text)
    assert "₹1,00,0 " in fee.text and "₹1,00,0" in fee.note


def test_chunks_are_traceable_and_unique(chunks):
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.source and c.section and c.page > 0 for c in chunks)


def test_pack_moves_a_list_intro_with_its_items():
    pieces = [(1, "a" * 60), (1, "Limits:"), (1, "- " + "b" * 60), (1, "- " + "c" * 60)]
    first, second = pack(pieces, 100)[:2]
    assert "Limits:" not in first[1]
    assert second[1].startswith("Limits:")
