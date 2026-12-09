import pytest

from paperbookai.errors import IngestError
from paperbookai.models import Notebook
from paperbookai.retrieval import SemanticRetriever
from paperbookai.storage.vectors import Chunk, VectorStore
from fakes import FakeEmbedder

COLLECTION = "nb-test-0001"


def notebook(model="model-x"):
    return Notebook(id="n1", name="N", embedding_model=model, collection=COLLECTION,
                    created_at="2026-12-07T00:00:00+00:00")


def store_chunks(tmp_path, emb, texts):
    vectors = VectorStore(tmp_path / "chroma")
    vectors.add(COLLECTION, [
        Chunk(f"s1:{i}", t, emb.vector_for(t), "s1", "a.pdf", i + 1, i + 1)
        for i, t in enumerate(texts)
    ])
    return vectors


def test_semantic_retriever_uses_notebook_model(tmp_path):
    emb = FakeEmbedder()
    vectors = store_chunks(tmp_path, emb, ["alpha"])
    emb.calls.clear()
    SemanticRetriever(emb, vectors).retrieve(notebook("model-x"), "query", 3)
    assert emb.calls == [("model-x", ["query"])]


def test_semantic_retriever_sorted_highest_first(tmp_path):
    emb = FakeEmbedder()
    vectors = store_chunks(tmp_path, emb, ["alpha", "beta", "gamma"])
    hits = SemanticRetriever(emb, vectors).retrieve(notebook(), "beta", 3)
    sims = [h.similarity for h in hits]
    assert len(hits) == 3
    assert sims == sorted(sims, reverse=True)
    assert hits[0].text == "beta"


def test_semantic_retriever_k_larger_than_collection(tmp_path):
    emb = FakeEmbedder()
    vectors = store_chunks(tmp_path, emb, ["alpha"])
    hits = SemanticRetriever(emb, vectors).retrieve(notebook(), "alpha", 5)
    assert len(hits) == 1


def test_semantic_retriever_bad_vector(tmp_path):
    vectors = VectorStore(tmp_path / "chroma")
    with pytest.raises(IngestError):
        SemanticRetriever(FakeEmbedder(dims=0), vectors).retrieve(notebook(), "q", 5)
