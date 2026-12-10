"""ChromaDB vector store: one cosine collection per notebook.

Chroma telemetry is off and its default embedding model is never used; callers
always pass their own embeddings.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast
import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from paperbookai.errors import StorageError


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    embedding: list[float]
    source_id: str
    filename: str
    page_start: int
    page_end: int


class ChunkMeta(TypedDict):
    """The metadata stored with every chunk; `add` writes exactly these keys."""

    source_id: str
    filename: str
    page_start: int
    page_end: int


@dataclass(frozen=True)
class ChunkHit:
    id: str
    text: str
    source_id: str
    filename: str
    page_start: int
    page_end: int
    similarity: float


class VectorStore:
    def __init__(self, path: Path) -> None:
        try:
            self._client = chromadb.PersistentClient(
                path=str(path), settings=Settings(anonymized_telemetry=False)
            )
        except Exception as exc:  # chromadb raises several unrelated types here
            raise StorageError(f"Cannot open vector store {path}: {exc}") from exc

    def _existing(self, collection: str):
        try:
            return self._client.get_collection(collection, embedding_function=None)
        except NotFoundError:
            return None

    def add(self, collection: str, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        
        col = self._client.get_or_create_collection(
            collection,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

        step = max(1, self._client.get_max_batch_size())

        for i in range(0, len(chunks), step):
            batch = chunks[i : i + step]
            embeddings: list[Sequence[float]] = [c.embedding for c in batch]
            
            col.add(
                ids=[c.id for c in batch],
                embeddings=embeddings,
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "source_id": c.source_id,
                        "filename": c.filename,
                        "page_start": c.page_start,
                        "page_end": c.page_end,
                    }
                    for c in batch
                ],
            )

    def query(self, collection: str, embedding: list[float], k: int) -> list[ChunkHit]:
        col = self._existing(collection)

        if col is None:
            return []
        
        count = col.count()
        if count == 0:
            return []
        
        res = col.query(
            query_embeddings=[embedding],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )

        docs, metas, dists = res["documents"], res["metadatas"], res["distances"]

        if docs is None or metas is None or dists is None:
            raise StorageError(f"Vector store returned an incomplete result for {collection}.")
        
        hits = []

        for id_, text, raw_meta, dist in zip(res["ids"][0], docs[0], metas[0], dists[0]):
            meta = cast(ChunkMeta, raw_meta)
            hits.append(
                ChunkHit(
                    id=id_,
                    text=text,
                    source_id=meta["source_id"],
                    filename=meta["filename"],
                    page_start=int(meta["page_start"]),
                    page_end=int(meta["page_end"]),
                    similarity=1.0 - dist,
                )
            )
        return hits

    def delete_source(self, collection: str, source_id: str) -> None:
        col = self._existing(collection)
        if col is not None:
            col.delete(where={"source_id": source_id})

    def delete_collection(self, collection: str) -> None:
        try:
            self._client.delete_collection(collection)
        except NotFoundError:
            pass

    def collection_names(self) -> list[str]:
        return [c.name if hasattr(c, "name") else str(c) for c in self._client.list_collections()]

    def source_ids(self, collection: str) -> set[str]:
        col = self._existing(collection)
        if col is None:
            return set()
        
        metas = col.get(include=["metadatas"])["metadatas"] or []

        return {cast(ChunkMeta, m)["source_id"] for m in metas}
