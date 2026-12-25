"""Vector index in ChromaDB, rebuilt only when its inputs change.

Run `python -m app.index` to build it ahead of time.
"""

import hashlib
import logging
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from fastembed import TextEmbedding

from .chunker import DOCUMENTS, Chunk, chunk_all
from .config import settings

log = logging.getLogger("finbase.index")

COLLECTION = "finbase"


@lru_cache(maxsize=2)
def embedder(model: str) -> TextEmbedding:
    return TextEmbedding(model)


def fingerprint(data_dir: Path, chunk_size: int, model: str) -> str:
    """Changes when a PDF, the chunking code or a setting changes."""
    digest = hashlib.sha256(f"{chunk_size}|{model}".encode())
    code = Path(__file__).parent
    for path in [*(data_dir / name for name in DOCUMENTS), code / "chunker.py", code / "pdf_loader.py"]:
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def open_index(
    data_dir: Path = settings.data_dir,
    index_dir: Path = settings.index_dir,
    chunk_size: int = settings.chunk_size,
    model: str = settings.embedding_model,
) -> chromadb.Collection:
    client = chromadb.PersistentClient(
        path=str(index_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )
    version = fingerprint(data_dir, chunk_size, model)
    if COLLECTION in [c.name for c in client.list_collections()]:
        collection = client.get_collection(COLLECTION, embedding_function=None)
        if collection.metadata.get("version") == version:
            return collection
        client.delete_collection(COLLECTION)

    chunks = chunk_all(data_dir, chunk_size)
    collection = build_collection(client, chunks, model, version)
    log.info("indexed %d chunks from %d documents", len(chunks), len(DOCUMENTS))
    return collection


def build_collection(
    client: chromadb.ClientAPI,
    chunks: list[Chunk],
    model: str,
    version: str = "",
    name: str = COLLECTION,
) -> chromadb.Collection:
    # Small batches: texts are padded to the longest in a batch, which costs time and memory.
    texts = sorted({c.embed_text for c in chunks}, key=len)
    vectors = dict(zip(texts, embedder(model).embed(texts, batch_size=8)))
    collection = client.create_collection(
        name,
        metadata={"version": version, "embedding_model": model},
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    collection.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=[vectors[c.embed_text] for c in chunks],
        metadatas=[c.metadata() for c in chunks],
    )
    return collection


def read_chunks(collection: chromadb.Collection) -> list[Chunk]:
    stored = collection.get(include=["documents", "metadatas"])
    return [
        Chunk(id=id_, text=text, **meta)
        for id_, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])
    ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(f"{open_index().count()} chunks in {settings.index_dir}")
