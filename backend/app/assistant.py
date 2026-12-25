"""Question in, grounded answer with citations out."""

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace

from .checks import unsupported_figures
from .config import settings
from .llm import Draft, GroqLLM, LLMError, format_context
from .retriever import Hit, Retriever

log = logging.getLogger("finbase.assistant")

NOT_FOUND = (
    "I couldn't find this in the FinBase policy documents, so I can't give you a reliable "
    "answer. Please contact FinBase support through the in-app chat."
)
LLM_DOWN = (
    "I can't write an answer right now, but these are the policy sections closest to your question."
)
UNVERIFIED = (
    "I couldn't confirm every figure in my answer against the policy documents, so here are "
    "the relevant sections instead."
)

HISTORY_TURNS = 6
CACHE_SIZE = 256


@dataclass
class Result:
    status: str  # "answered" | "not_found" | "passages_only"
    answer: str
    sources: list[Hit] = field(default_factory=list)
    search_query: str = ""
    retrieved: list[Hit] = field(default_factory=list)  # for evaluation


class Assistant:
    def __init__(self, retriever: Retriever, llm: GroqLLM):
        self.retriever = retriever
        self.llm = llm
        self._cache: OrderedDict[str, Result] = OrderedDict()

    def ask(self, question: str, history: list[tuple[str, str]] | None = None) -> Result:
        started = time.perf_counter()
        query = self._standalone(question, history or [])
        key = " ".join(query.lower().split()).rstrip("?. ")
        cached = key in self._cache
        if cached:
            self._cache.move_to_end(key)
            result = self._cache[key]
        else:
            result = self._answer(query)
            if result.status != "passages_only":  # do not remember outages
                self._cache[key] = result
                if len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        log.info(
            "status=%s cached=%s ms=%d sources=%s",
            result.status,
            cached,
            (time.perf_counter() - started) * 1000,
            [h.chunk.id for h in result.sources],
        )
        return replace(result, search_query=query)

    def _standalone(self, question: str, history: list[tuple[str, str]]) -> str:
        """History is only used here, to complete the question. It never reaches the
        answering prompt, so an earlier reply cannot become a source of facts."""
        if not history:
            return question
        try:
            return self.llm.rewrite(question, history[-HISTORY_TURNS:])
        except LLMError as error:
            log.warning("rewrite failed: %s", error)
            previous = next((text for role, text in reversed(history) if role == "user"), "")
            return f"{previous} {question}".strip()

    def _answer(self, query: str) -> Result:
        hits = self.retriever.search(query, settings.top_k)
        if max((h.similarity for h in hits), default=0) < settings.min_similarity:
            return Result("not_found", NOT_FOUND, retrieved=hits)

        correction = ""
        for _ in range(2):
            try:
                draft = self.llm.answer(query, hits, correction)
            except LLMError as error:
                log.warning("answer failed: %s", error)
                return Result("passages_only", LLM_DOWN, hits[:3], retrieved=hits)
            if not draft.answerable:
                return Result("not_found", NOT_FOUND, retrieved=hits)
            correction = self._problem(draft, query, hits)
            if not correction:
                cited = [hits[n - 1] for n in dict.fromkeys(draft.sources)]
                return Result("answered", draft.answer.strip(), cited, retrieved=hits)
            log.warning("draft rejected: %s", correction)
        return Result("passages_only", UNVERIFIED, hits[:3], retrieved=hits)

    @staticmethod
    def _problem(draft: Draft, query: str, hits: list[Hit]) -> str:
        """Why a draft cannot be shown, or an empty string if it can."""
        if not draft.sources or any(not 1 <= n <= len(hits) for n in draft.sources):
            return f"cite at least one passage, using numbers 1 to {len(hits)}."
        extra = unsupported_figures(draft.answer, format_context(hits), query)
        if extra:
            listed = ", ".join(f"{n:g}" for n in extra)
            return f"these figures are not in the passages: {listed}. Use only figures as written."
        return ""
