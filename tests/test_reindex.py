import re
import sqlite3
from pathlib import Path

import pymupdf
import pytest
from fakes import FakeEmbedder

from paperbookai.config import AppConfig, FuelixConfig
from paperbookai.core import Paperbook
from paperbookai.errors import ReindexBlocked
from paperbookai.llm import FuelixError
from paperbookai.models import ReindexProgress, ReindexResult
from paperbookai.storage.db import Database

ATTN = Path(__file__).parent / "data" / "pdfs" / "attention_is_all_you_need_article.pdf"
TEXT = "The quick brown fox jumps over the lazy dog. " * 6


def make_pdf(path: Path, texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 770), text)
    path.write_bytes(doc.tobytes())
    return path


@pytest.fixture
def config(tmp_path):
    return AppConfig(fuelix=FuelixConfig(api_key="k", base_url="https://fx.test"),
                     data_dir=tmp_path / "pb", log_level="INFO")


@pytest.fixture
def fake():
    return FakeEmbedder()


@pytest.fixture
def book(config, fake):
    with Paperbook.open(config, embedder=fake) as b:
        yield b


@pytest.fixture
def two(book, tmp_path):
    """A notebook holding the Attention paper and a 2-page PDF."""
    nb = book.create_notebook("Papers")
    book.add_pdf(nb.id, ATTN)
    book.add_pdf(nb.id, make_pdf(tmp_path / "small.pdf", [TEXT, TEXT + "more"]))
    return nb


def chunks_of(book, collection):
    return book._vectors.query(collection, [1.0] * 8, 10_000)


def nb_collections(book, nb):
    return [n for n in book._vectors.collection_names() if n.startswith(f"nb-{nb.id}-")]


def set_sql(book, sql, *args):
    book._db._conn.execute(sql, args)


def test_reindex_swaps_collection_and_model(book, two):
    old = book.get_notebook(two.id).collection
    before = chunks_of(book, old)
    result = book.reindex(two.id)
    nb = book.get_notebook(two.id)
    assert re.fullmatch(rf"nb-{two.id}-[0-9a-f]{{8}}", nb.collection)
    assert nb.collection != old
    assert nb.embedding_model == "text-embedding-3-large"
    assert old not in book._vectors.collection_names()
    assert result.sources == 2
    assert result.chunks == len(before)
    after = chunks_of(book, nb.collection)
    assert {c.id for c in after} == {c.id for c in before}
    assert {(c.id, c.filename) for c in after} == {(c.id, c.filename) for c in before}


def test_reindex_from_old_model(book, fake, two, tmp_path):
    set_sql(book, "UPDATE notebook SET embedding_model = 'old-model' WHERE id = ?", two.id)
    fake.calls.clear()
    book.reindex(two.id)
    assert book.get_notebook(two.id).embedding_model == "text-embedding-3-large"
    assert fake.calls and {m for m, _ in fake.calls} == {"text-embedding-3-large"}
    book.add_pdf(two.id, make_pdf(tmp_path / "third.pdf", [TEXT + "third"]))


def test_reindex_reports_progress(book, two):
    names = [s.filename for s in book.list_sources(two.id)]
    seen = []
    book.reindex(two.id, seen.append)
    assert seen == [ReindexProgress(0, 2, names[0]), ReindexProgress(1, 2, names[1])]
    assert [(p.done, p.total, p.filename) for p in seen] == [
        (0, 2, names[0]), (1, 2, names[1])]


def test_reindex_repairs_missing_chunks(config, fake, tmp_path):
    with Paperbook.open(config, embedder=fake) as b:
        nb = b.create_notebook("Papers")
        b.add_pdf(nb.id, ATTN)
        b.add_pdf(nb.id, make_pdf(tmp_path / "small.pdf", [TEXT]))
        b._vectors.delete_collection(b.get_notebook(nb.id).collection)
    with Paperbook.open(config, embedder=fake) as b:
        assert b.startup_warnings
        b.reindex(nb.id)
    with Paperbook.open(config, embedder=fake) as b:
        assert b.startup_warnings == ()
        assert b._vectors.source_ids(b.get_notebook(nb.id).collection) == {
            s.id for s in b.list_sources(nb.id)}
        assert len(b.list_sources(nb.id)) == 2


def test_reindex_blocked_by_missing_pdf(book, fake, two):
    victim = book.list_sources(two.id)[1]
    book._files.path(two.id, victim.id).unlink()
    before = book.get_notebook(two.id)
    fake.calls.clear()
    with pytest.raises(ReindexBlocked, match="small.pdf"):
        book.reindex(two.id)
    assert fake.calls == []
    assert book.get_notebook(two.id) == before
    assert nb_collections(book, two) == [before.collection]


def test_reindex_blocked_by_altered_pdf(book, fake, two, tmp_path):
    victim = book.list_sources(two.id)[1]
    other = make_pdf(tmp_path / "other.pdf", ["Something else entirely. " * 8])
    book._files.path(two.id, victim.id).write_bytes(other.read_bytes())
    fake.calls.clear()
    with pytest.raises(ReindexBlocked, match="small.pdf"):
        book.reindex(two.id)
    assert fake.calls == []


@pytest.mark.parametrize("error", [FuelixError("boom"), KeyboardInterrupt()])
def test_reindex_failure_keeps_old_index(book, fake, two, error):
    before = book.get_notebook(two.id)
    old_ids = {c.id for c in chunks_of(book, before.collection)}
    fake.calls.clear()
    fake.fail_on_call = 2
    fake.error = error
    with pytest.raises(type(error)):
        book.reindex(two.id)
    assert book.get_notebook(two.id) == before
    assert {c.id for c in chunks_of(book, before.collection)} == old_ids
    assert nb_collections(book, two) == [before.collection]


def test_reindex_swap_failure_removes_new_collection(book, two, monkeypatch):
    before = book.get_notebook(two.id)
    old_ids = {c.id for c in chunks_of(book, before.collection)}

    def boom(self, *args, **kwargs):
        raise sqlite3.OperationalError("disk is full")

    monkeypatch.setattr(Database, "swap_index", boom)
    with pytest.raises(sqlite3.OperationalError):
        book.reindex(two.id)
    assert book.get_notebook(two.id) == before
    assert {c.id for c in chunks_of(book, before.collection)} == old_ids
    assert nb_collections(book, two) == [before.collection]


def test_reindex_ctrl_c_just_after_swap_commit_keeps_new_index(book, two, config, monkeypatch):
    before = book.get_notebook(two.id)
    real = Database.swap_index

    def commit_then_interrupt(self, *args, **kwargs):
        real(self, *args, **kwargs)  # the swap is committed ...
        raise KeyboardInterrupt  # ... and then Ctrl+C lands

    monkeypatch.setattr(Database, "swap_index", commit_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        book.reindex(two.id)
    monkeypatch.undo()
    nb = book.get_notebook(two.id)
    assert nb.collection != before.collection
    assert nb_collections(book, two) == [nb.collection]
    expected = {s.id for s in book.list_sources(two.id)}
    assert book._vectors.source_ids(nb.collection) == expected
    book.close()
    with Paperbook.open(config, embedder=FakeEmbedder()) as again:
        assert again.startup_warnings == ()


def test_reindex_updates_skipped_pages(book, tmp_path):
    nb = book.create_notebook("Gaps")
    src = book.add_pdf(nb.id, make_pdf(tmp_path / "gap.pdf", [TEXT, "", TEXT + "x"])).source
    assert (src.pages, src.skipped_pages) == (3, (2,))
    set_sql(book, "UPDATE source SET skipped_pages = '[]', pages = 99 WHERE id = ?", src.id)
    book.reindex(nb.id)
    fixed = book.list_sources(nb.id)[0]
    assert (fixed.pages, fixed.skipped_pages) == (3, (2,))


def test_reindex_returns_skipped_pages_by_source(book, tmp_path):
    nb = book.create_notebook("Gaps")
    src = book.add_pdf(nb.id, make_pdf(tmp_path / "gap.pdf", [TEXT, "", TEXT + "x"])).source
    result = book.reindex(nb.id)
    assert result.skipped_pages == {src.id: (2,)}


def test_reindex_empty_notebook(book):
    nb = book.create_notebook("Empty")
    set_sql(book, "UPDATE notebook SET embedding_model = 'old-model' WHERE id = ?", nb.id)
    assert book.reindex(nb.id) == ReindexResult(0, 0, {})
    assert book.get_notebook(nb.id).embedding_model == "text-embedding-3-large"
