"""Compare retrieval settings on the answerable questions. No LLM or API key needed.

    python evaluation/eval_retrieval.py
"""

from dataclasses import replace
from functools import cache, lru_cache

import chromadb
from common import RESULTS, load_questions, markdown_table, section_key

import app.chunker
import app.retriever
from app.chunker import chunk_all
from app.config import settings
from app.index import build_collection, embedder
from app.retriever import Retriever

BGE = "BAAI/bge-small-en-v1.5"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"

# name, chunk size, model, mode, k, keep the FAQ copies
CONFIGS = [
    ("**Chosen: hybrid, 700, k=5**", 700, BGE, "hybrid", 5, False),
    ("Vector only", 700, BGE, "vector", 5, False),
    ("Keyword only", 700, BGE, "keyword", 5, False),
    ("k=3", 700, BGE, "hybrid", 3, False),
    ("k=8", 700, BGE, "hybrid", 8, False),
    ("Chunk size 350", 350, BGE, "hybrid", 5, False),
    ("Chunk size 1200", 1200, BGE, "hybrid", 5, False),
    ("all-MiniLM-L6-v2", 700, MINILM, "hybrid", 5, False),
    ("Repeated FAQs left in", 700, BGE, "hybrid", 5, True),
]


class CachedQueries:
    def __init__(self, model: str):
        self._model = embedder(model)
        self._seen: dict[str, list] = {}

    def query_embed(self, text: str) -> list:
        if text not in self._seen:
            self._seen[text] = list(self._model.query_embed(text))
        return self._seen[text]


def with_copies(chunks):
    """Undo FAQ de-duplication: each repeated question becomes separate records again."""
    return [
        replace(c, id=f"{c.id}-{n}") for c in chunks for n in range(c.repeats if c.faq else 1)
    ]


def evaluate(retriever: Retriever, questions: list[dict], mode: str, k: int) -> dict:
    precision = recall = reciprocal = hit = 0.0
    misses = []
    for q in questions:
        # Follow-ups are searched after rewriting; here the previous question stands in.
        previous = next((t for r, t in reversed(q.get("history", [])) if r == "user"), "")
        found = [
            section_key(h.chunk)
            for h in retriever.search(f"{previous} {q['question']}".strip(), k, mode)
        ]
        relevant = [f in q["sections"] for f in found]
        precision += sum(relevant) / k
        recall += len(set(found) & set(q["sections"])) / len(q["sections"])
        reciprocal += 1 / (relevant.index(True) + 1) if any(relevant) else 0
        hit += any(relevant)
        if not any(relevant):
            misses.append(q["id"])
    n = len(questions)
    return {
        "hit": hit / n, "recall": recall / n, "precision": precision / n,
        "mrr": reciprocal / n, "misses": misses,
    }  # fmt: skip


def main() -> None:
    # Parsing does not depend on the configuration, so read each PDF once.
    app.chunker.load_blocks = cache(app.chunker.load_blocks)
    # The same questions are searched under every configuration; embed them once.
    app.retriever.embedder = lru_cache(CachedQueries)
    questions = [q for q in load_questions() if q["sections"]]
    built: dict[tuple, Retriever] = {}
    rows = []
    for name, size, model, mode, k, copies in CONFIGS:
        key = (size, model, copies)
        if key not in built:
            chunks = chunk_all(settings.data_dir, size)
            chunks = with_copies(chunks) if copies else chunks
            client = chromadb.EphemeralClient()
            label = f"eval-{len(built)}"
            built[key] = Retriever(build_collection(client, chunks, model, name=label))
        m = evaluate(built[key], questions, mode, k)
        rows.append(
            [name, len(built[key].chunks)]
            + [f"{m[x]:.2f}" for x in ("hit", "recall", "precision", "mrr")]
            + [", ".join(m["misses"]) or "none"]
        )
        print(rows[-1], flush=True)

    table = markdown_table(
        ["Configuration", "Chunks", "Hit rate", "Recall", "Precision", "MRR", "Missed questions"],
        rows,
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "retrieval.md").write_text(
        f"# Retrieval results\n\n{len(questions)} answerable questions.\n\n{table}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
