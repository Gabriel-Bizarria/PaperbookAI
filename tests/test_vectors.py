import re

import pytest

from paperbookai.errors import StorageError
from paperbookai.storage.vectors import Chunk, VectorStore


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "chroma")


def chunk(source_id, n, emb, pages=(1, 1)):
    return Chunk(id=f"{source_id}:{n}", text=f"text {n}", embedding=emb, source_id=source_id,
                 filename="a.pdf", page_start=pages[0], page_end=pages[1])


def test_telemetry_is_off(store):
    assert store._client.get_settings().anonymized_telemetry is False


def test_cosine_similarity(store):
    store.add("nb-a", [chunk("s1", 0, [1.0, 0.0, 0.0]), chunk("s1", 1, [0.0, 1.0, 0.0])])
    hits = store.query("nb-a", [2.0, 0.0, 0.0], k=2)
    assert hits[0].id == "s1:0" and hits[0].similarity == pytest.approx(1.0, abs=1e-6)
    assert hits[1].similarity == pytest.approx(0.0, abs=1e-6)


def test_query_returns_text_and_pages(store):
    store.add("nb-a", [chunk("s1", 0, [1.0, 0.0], pages=(4, 5))])
    h = store.query("nb-a", [1.0, 0.0], k=5)[0]
    assert (h.text, h.source_id, h.filename, h.page_start, h.page_end) == ("text 0", "s1", "a.pdf", 4, 5)


def test_collections_are_isolated(store):
    store.add("nb-a", [chunk("sa", 0, [1.0, 0.0])])
    store.add("nb-b", [chunk("sb", 0, [1.0, 0.0])])
    assert [h.source_id for h in store.query("nb-b", [1.0, 0.0], k=5)] == ["sb"]


def test_query_missing_collection_is_empty(store):
    assert store.query("nb-none", [1.0, 0.0], k=5) == []


def test_delete_source_keeps_other_sources(store):
    store.add("nb-a", [chunk("s1", 0, [1.0, 0.0]), chunk("s2", 0, [0.0, 1.0])])
    store.delete_source("nb-a", "s1")
    assert store.source_ids("nb-a") == {"s2"}


def test_delete_collection_is_idempotent(store):
    store.add("nb-a", [chunk("s1", 0, [1.0, 0.0])])
    store.delete_collection("nb-a")
    store.delete_collection("nb-a")
    assert "nb-a" not in store.collection_names()
    assert store.source_ids("nb-a") == set()


def test_unusable_folder_raises_storage_error(tmp_path):
    folder = tmp_path / "chroma"
    folder.mkdir()
    (folder / "chroma.sqlite3").write_bytes(b"this is not a database" * 100)
    with pytest.raises(StorageError, match=re.escape(str(folder))):
        VectorStore(folder)


def test_add_splits_into_max_batch_size(store, monkeypatch):
    monkeypatch.setattr(store._client, "get_max_batch_size", lambda: 3)
    from chromadb.api.models.Collection import Collection

    calls = []
    real_add = Collection.add

    def spy(self, *args, **kwargs):
        calls.append(len(kwargs["ids"]))
        return real_add(self, *args, **kwargs)

    monkeypatch.setattr(Collection, "add", spy)
    store.add("nb-a", [chunk("s1", i, [1.0, float(i)]) for i in range(7)])
    assert calls == [3, 3, 1]
    assert store.source_ids("nb-a") == {"s1"}
    assert store._client.get_collection("nb-a", embedding_function=None).count() == 7
