"""Hybrid retrieval: dense vectors and BM25, combined by reciprocal rank fusion.

Vectors handle paraphrases ("closing my loan early" -> foreclosure). BM25 handles
exact tokens that embeddings blur together: "U69", "Form 15G", "Neo" vs "Luxe".
"""

import re
from dataclasses import dataclass

import chromadb
from rank_bm25 import BM25Okapi

from .chunker import Chunk
from .index import embedder, read_chunks

RRF_K = 60
CANDIDATES = 20
# Standards sections are internal boilerplate that mentions every topic. They
# stay searchable, but should only win when no policy text matches.
KIND_WEIGHT = {"policy": 1.0, "faq": 1.0, "standards": 0.6}

_STOPWORDS = set(
    "a an and any are as at be by can do does for from get have how i if in is it me my of on "
    "or the there to what when which who will with you your finbase".split()
)


@dataclass
class Hit:
    chunk: Chunk
    similarity: float  # cosine similarity to the question, 0..1
    score: float  # fused rank score, only meaningful for ordering


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+(?:\.\d+)?", text.lower().replace(",", ""))
    # Light plural folding, so "charges" matches "charge".
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words
        if w not in _STOPWORDS
    ]


class Retriever:
    def __init__(self, collection: chromadb.Collection):
        self.collection = collection
        self.model = collection.metadata["embedding_model"]
        self.chunks = {c.id: c for c in read_chunks(collection)}
        self._ids = list(self.chunks)
        self._bm25 = BM25Okapi([tokenize(c.embed_text) for c in self.chunks.values()])

    def _by_vector(self, question: str) -> dict[str, float]:
        """Similarity of every chunk. The index is small enough to score in full."""
        vector = next(iter(embedder(self.model).query_embed(question)))
        found = self.collection.query(
            query_embeddings=[vector], n_results=len(self._ids), include=["distances"]
        )
        return {i: 1 - d for i, d in zip(found["ids"][0], found["distances"][0])}

    def _by_keyword(self, question: str) -> list[str]:
        scores = self._bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self._ids, scores), key=lambda pair: -pair[1])
        return [i for i, score in ranked[:CANDIDATES] if score > 0]

    def search(self, question: str, k: int, mode: str = "hybrid") -> list[Hit]:
        similarity = self._by_vector(question)
        rankings = []
        if mode in ("hybrid", "vector"):
            rankings.append(sorted(similarity, key=similarity.get, reverse=True)[:CANDIDATES])
        if mode in ("hybrid", "keyword"):
            rankings.append(self._by_keyword(question))

        fused: dict[str, float] = {}
        for ranking in rankings:
            for rank, id_ in enumerate(ranking, start=1):
                weight = KIND_WEIGHT[self.chunks[id_].kind]
                fused[id_] = fused.get(id_, 0) + weight / (RRF_K + rank)

        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [Hit(self.chunks[i], similarity.get(i, 0.0), fused[i]) for i in best]
