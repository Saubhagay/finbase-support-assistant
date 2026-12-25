import pytest

from app.assistant import Assistant
from app.checks import figures, unsupported_figures
from app.chunker import Chunk
from app.llm import Draft, LLMError
from app.retriever import Hit

RULE = "The foreclosure charge is 3% of the outstanding principal before 24 months."


def hit(text=RULE, similarity=0.9):
    chunk = Chunk(
        text, "policy", "sample_5.pdf", "Personal Loans", "personal_loans", "Section 6.2: Rules", 3
    )
    return Hit(chunk, similarity, 1.0)


class FakeRetriever:
    def __init__(self, *hits):
        self.hits = list(hits)
        self.queries = []

    def search(self, question, k):
        self.queries.append(question)
        return self.hits


class FakeLLM:
    """Returns the given drafts in order; an exception instance is raised instead."""

    def __init__(self, *drafts, rewritten="standalone question"):
        self.drafts = list(drafts)
        self.rewritten = rewritten
        self.corrections = []

    def answer(self, question, hits, correction=""):
        self.corrections.append(correction)
        draft = self.drafts.pop(0)
        if isinstance(draft, Exception):
            raise draft
        return draft

    def rewrite(self, question, history):
        if isinstance(self.rewritten, Exception):
            raise self.rewritten
        return self.rewritten


GOOD = Draft(True, "The charge is 3% of the outstanding principal.", [1])
WRONG = Draft(True, "The charge is 3.49% of the outstanding principal.", [1])


def test_answer_cites_the_retrieved_chunk():
    source = hit()
    result = Assistant(FakeRetriever(source), FakeLLM(GOOD)).ask("What is the charge?")
    assert result.status == "answered"
    assert result.sources == [source]


def test_weak_match_is_refused_without_calling_the_model():
    llm = FakeLLM()
    result = Assistant(FakeRetriever(hit(similarity=0.4)), llm).ask("Who won the cricket?")
    assert result.status == "not_found"
    assert llm.corrections == []


def test_unanswerable_shows_no_sources():
    llm = FakeLLM(Draft(False, "", []))
    result = Assistant(FakeRetriever(hit()), llm).ask("Do you offer home loans?")
    assert result.status == "not_found" and result.sources == []


def test_invented_figure_is_sent_back_once():
    llm = FakeLLM(WRONG, GOOD)
    result = Assistant(FakeRetriever(hit()), llm).ask("What is the charge?")
    assert result.status == "answered" and "3%" in result.answer
    assert "3.49" in llm.corrections[1]


@pytest.mark.parametrize("bad", [WRONG, Draft(True, "It is 3%.", [7]), Draft(True, "It is 3%.", [])])
def test_answer_that_stays_unsupported_is_never_shown(bad):
    result = Assistant(FakeRetriever(hit()), FakeLLM(bad, bad)).ask("What is the charge?")
    assert result.status == "passages_only"
    assert bad.answer not in result.answer


def test_outage_falls_back_to_passages_and_is_not_cached():
    assistant = Assistant(FakeRetriever(hit()), FakeLLM(LLMError("429"), GOOD))
    assert assistant.ask("What is the charge?").status == "passages_only"
    assert assistant.ask("What is the charge?").status == "answered"


def test_repeated_question_uses_the_cache():
    assistant = Assistant(FakeRetriever(hit()), FakeLLM(GOOD))
    first = assistant.ask("What is the charge?")
    assert assistant.ask("what is the charge").answer == first.answer


def test_follow_up_is_searched_as_a_standalone_question():
    retriever = FakeRetriever(hit())
    assistant = Assistant(retriever, FakeLLM(GOOD, rewritten="Foreclosure charge after 2 years?"))
    assistant.ask("And after 2 years?", [("user", "Foreclosure charge at 18 months?")])
    assert retriever.queries == ["Foreclosure charge after 2 years?"]


def test_follow_up_still_works_when_rewriting_fails():
    retriever = FakeRetriever(hit())
    assistant = Assistant(retriever, FakeLLM(GOOD, rewritten=LLMError("timeout")))
    assistant.ask("And after 2 years?", [("user", "Foreclosure charge?"), ("assistant", "3%")])
    assert retriever.queries == ["Foreclosure charge? And after 2 years?"]


def test_figures_are_compared_by_value():
    assert figures("₹1,00,000 at 3.0%") == {100000, 3}
    assert unsupported_figures("3% on ₹50,000", "3.0% up to ₹50000", "") == []
    assert unsupported_figures("3.49%", "3%", "") == [3.49]
    assert unsupported_figures("1. Under Section 4.2 it is 3%", "3%", "") == []
