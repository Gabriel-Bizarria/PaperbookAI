"""Retrieval behind one interface, so a BM25 or hybrid retriever can be added later."""

from typing import Protocol
from paperbookai.errors import IngestError
from paperbookai.ingest import Embedder
from paperbookai.models import Notebook
from paperbookai.storage.vectors import ChunkHit, VectorStore


class Retriever(Protocol):
    def retrieve(self, notebook: Notebook, query: str, k: int) -> list[ChunkHit]:
        """Return up to `k` hits from the notebook, sorted by `similarity`, highest first.

        The not-found cutoff compares against `similarity`. A future retriever must give
        its hits a score on the same scale (cosine similarity), or the cutoff logic must
        move with it.
        """
        ...


class SemanticRetriever:
    def __init__(self, embedder: Embedder, vectors: VectorStore) -> None:
        self._embedder = embedder
        self._vectors = vectors

    def retrieve(self, notebook: Notebook, query: str, k: int) -> list[ChunkHit]:
        result = self._embedder.embed(notebook.embedding_model, [query])

        if len(result.vectors) != 1 or len(result.vectors[0]) == 0:
            raise IngestError("The embedding service did not return one vector for the question.")
        
        hits = self._vectors.query(notebook.collection, result.vectors[0], k)
        return sorted(hits, key=lambda h: h.similarity, reverse=True)
