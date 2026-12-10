import errno
import fcntl
import logging
import re
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from paperbookai.config import AppConfig, FuelixConfig
from paperbookai.core import Paperbook
from paperbookai.errors import (AlreadyRunning, DuplicateNotebookName, InvalidNotebookName,
                                NotebookNotFound, SourceNotFound, StorageError)
from paperbookai.logging_setup import setup_logging
from paperbookai.models import Message, Source
from paperbookai.storage.db import Database
from paperbookai.storage.files import PdfStore
from paperbookai.storage.vectors import Chunk, VectorStore


@pytest.fixture
def config(tmp_path):
    return AppConfig(fuelix=FuelixConfig(api_key="k", base_url="https://fx.test"),
                     data_dir=tmp_path / "pb", log_level="INFO")


@pytest.fixture
def book(config):
    with Paperbook.open(config) as b:
        yield b


def seed_source(book, nb, tmp_path, *, with_row=True):
    """Write a PDF, chunks, then the row: the order ingest uses."""
    src = Source(id=uuid4().hex, notebook_id=nb.id, kind="pdf", filename="paper.pdf",
                 sha256=uuid4().hex, pages=3, skipped_pages=(), created_at=datetime.now(UTC).isoformat())
    book._files.save(nb.id, src.id, b"%PDF-1.4")
    book._vectors.add(nb.collection, [Chunk(f"{src.id}:{i}", "t", [1.0, float(i)], src.id, "paper.pdf", 1, 1)
                                      for i in range(2)])
    if with_row:
        book._db.insert_source(src)
    return src


def nb_folder(config, nb):
    return config.data_dir / "files" / nb.id


def test_create_and_list(book):
    a = book.create_notebook("  Physics ")
    b = book.create_notebook("Biology")
    assert [n.name for n in book.list_notebooks()] == ["Physics", "Biology"]
    assert a.embedding_model == "text-embedding-3-large"
    assert re.fullmatch(r"nb-[0-9a-f]{32}-[0-9a-f]{8}", a.collection) and a.collection != b.collection


def test_bad_and_duplicate_names(book):
    for bad in ("", "   "):
        with pytest.raises(InvalidNotebookName):
            book.create_notebook(bad)
    book.create_notebook("Ética")
    with pytest.raises(DuplicateNotebookName):
        book.create_notebook(" ética ")


def test_stale_ids_raise_and_touch_nothing(book, tmp_path):
    nb = book.create_notebook("A")
    seed_source(book, nb, tmp_path)
    for call in (book.get_notebook, book.delete_notebook, book.list_sources, book.list_messages):
        with pytest.raises(NotebookNotFound):
            call("nope")
    with pytest.raises(SourceNotFound):
        book.remove_source("nope")
    assert len(book.list_sources(nb.id)) == 1


def test_notebooks_are_isolated(book, tmp_path):
    a, b = book.create_notebook("A"), book.create_notebook("B")
    sa, sb = seed_source(book, a, tmp_path), seed_source(book, b, tmp_path)
    assert {h.source_id for h in book._vectors.query(a.collection, [1.0, 0.0], k=10)} == {sa.id}
    assert [s.id for s in book.list_sources(b.id)] == [sb.id]


def test_delete_notebook_removes_everything(book, config, tmp_path):
    nb = book.create_notebook("A")
    seed_source(book, nb, tmp_path)
    book._db.insert_message(Message(uuid4().hex, nb.id, "user", "q", None, None,
                                    datetime.now(UTC).isoformat()))
    book.delete_notebook(nb.id)
    assert book.list_notebooks() == []
    assert nb.collection not in book._vectors.collection_names()
    assert not nb_folder(config, nb).exists()
    assert book._db.list_messages(nb.id) == [] and book._db.source_ids(nb.id) == set()


def test_remove_source_removes_only_that_source(book, config, tmp_path):
    nb = book.create_notebook("A")
    s1, s2 = seed_source(book, nb, tmp_path), seed_source(book, nb, tmp_path)
    book.remove_source(s1.id)
    assert [s.id for s in book.list_sources(nb.id)] == [s2.id]
    assert book._vectors.source_ids(nb.collection) == {s2.id}
    assert book._files.pdf_ids(nb.id) == {s2.id}


def test_recreated_name_starts_empty(book, tmp_path):
    old = book.create_notebook("A")
    seed_source(book, old, tmp_path)
    book.delete_notebook(old.id)
    new = book.create_notebook("A")
    assert new.id != old.id and new.collection != old.collection
    assert book.list_sources(new.id) == [] and book._vectors.source_ids(new.collection) == set()


def test_sweep_after_crash_in_delete_notebook(config, tmp_path):
    with Paperbook.open(config) as b:
        nb = b.create_notebook("A")
        b.create_notebook("B")  # another notebook keeps the database from looking lost
        seed_source(b, nb, tmp_path)
        b._db.delete_notebook(nb.id)          # crash right after the commit
    with Paperbook.open(config) as b:
        assert nb.collection not in b._vectors.collection_names()
        assert not nb_folder(config, nb).exists()


def test_sweep_keeps_everything_when_the_database_has_no_notebooks(config, tmp_path):
    with Paperbook.open(config) as b:
        nb = b.create_notebook("A")
        seed_source(b, nb, tmp_path)
        b._db.delete_notebook(nb.id)          # as if paperbook.db were lost or replaced
    with Paperbook.open(config) as b:
        assert nb.collection in b._vectors.collection_names()
        assert nb_folder(config, nb).exists()
        assert any("Nothing was deleted" in w for w in b.startup_warnings)


def test_sweep_after_crash_in_remove_source_and_add(config, tmp_path):
    with Paperbook.open(config) as b:
        nb = b.create_notebook("A")
        keep = seed_source(b, nb, tmp_path)
        removed = seed_source(b, nb, tmp_path)
        b._db.delete_source(removed.id)        # crash during remove
        half = seed_source(b, nb, tmp_path, with_row=False)   # crash during add
        temp = nb_folder(config, nb) / f".{uuid4().hex}.pdf.tmp"
        temp.write_bytes(b"half")
    with Paperbook.open(config) as b:
        assert b._vectors.source_ids(nb.collection) == {keep.id}
        assert b._files.pdf_ids(nb.id) == {keep.id}
        assert not temp.exists()
        assert half.id not in b._files.pdf_ids(nb.id)


def test_sweep_warns_about_missing_pdf(config, tmp_path):
    with Paperbook.open(config) as b:
        nb = b.create_notebook("A")
        src = seed_source(b, nb, tmp_path)
    (nb_folder(config, nb) / f"{src.id}.pdf").unlink()
    with Paperbook.open(config) as b:
        assert any("paper.pdf" in w for w in b.startup_warnings)
        assert [s.id for s in b.list_sources(nb.id)] == [src.id]


def test_second_open_is_refused(config):
    first = Paperbook.open(config)
    with pytest.raises(AlreadyRunning):
        Paperbook.open(config)
    first.close()
    Paperbook.open(config).close()


def test_lock_failure_other_than_busy_is_storage_error(config, monkeypatch):
    def broken(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(fcntl, "flock", broken)
    lock = re.escape(str(config.data_dir / ".lock"))
    with pytest.raises(StorageError, match=lock) as info:
        Paperbook.open(config)
    assert not isinstance(info.value, AlreadyRunning)


def test_sweep_leaves_foreign_files_alone(config, tmp_path):
    files = config.data_dir / "files"
    files.mkdir(parents=True)
    foreign = files / "taxes-2025"
    foreign.mkdir()
    (foreign / "return.pdf").write_bytes(b"%PDF-1.4")
    (foreign / "notes.txt").write_text("keep me")
    (files / "readme.txt").write_text("keep me")
    with Paperbook.open(config) as b:
        nb = b.create_notebook("A")
        seed_source(b, nb, tmp_path)
        folder = nb_folder(config, nb)
        (folder / "mine.pdf").write_bytes(b"%PDF-1.4")
        (folder / ".mine.pdf.tmp").write_bytes(b"half")
        (folder / "sub").mkdir()
    with Paperbook.open(config):
        pass
    assert (foreign / "return.pdf").read_bytes() == b"%PDF-1.4"
    assert (foreign / "notes.txt").read_text() == "keep me"
    assert (files / "readme.txt").read_text() == "keep me"
    assert (folder / "mine.pdf").exists() and (folder / ".mine.pdf.tmp").exists()
    assert (folder / "sub").is_dir()


def read_log(config):
    for h in logging.getLogger("paperbookai").handlers:
        h.flush()
    return (config.data_dir / "logs" / "app.log").read_text()


def test_sweep_is_best_effort(config, tmp_path, monkeypatch):
    setup_logging(config.data_dir, "INFO")
    with Paperbook.open(config) as b:
        nb = b.create_notebook("A")
        keep = seed_source(b, nb, tmp_path)
        bad, good = seed_source(b, nb, tmp_path), seed_source(b, nb, tmp_path)
        b._db.delete_source(bad.id)
        b._db.delete_source(good.id)
    real = PdfStore.delete_pdf

    def flaky(self, notebook_id, source_id):
        if source_id == bad.id:
            raise PermissionError("locked")
        real(self, notebook_id, source_id)

    monkeypatch.setattr(PdfStore, "delete_pdf", flaky)
    with Paperbook.open(config) as b:
        assert b._files.pdf_ids(nb.id) == {keep.id, bad.id}
        assert b._vectors.source_ids(nb.collection) == {keep.id}
    text = read_log(config)
    assert "WARNING" in text and bad.id in text and "locked" in text


def fail(*args):
    raise RuntimeError("chroma is unhappy")


def test_delete_notebook_succeeds_when_cleanup_fails(book, config, tmp_path, monkeypatch):
    setup_logging(config.data_dir, "INFO")
    nb = book.create_notebook("A")
    seed_source(book, nb, tmp_path)
    monkeypatch.setattr(VectorStore, "delete_collection", fail)
    book.delete_notebook(nb.id)
    assert book.list_notebooks() == []
    assert not nb_folder(config, nb).exists()  # the later cleanup step still ran
    text = read_log(config)
    assert "WARNING paperbookai.core" in text and "chroma is unhappy" in text


def test_delete_notebook_logs_a_failed_file_cleanup(book, config, tmp_path, monkeypatch):
    setup_logging(config.data_dir, "INFO")
    nb = book.create_notebook("A")
    seed_source(book, nb, tmp_path)
    monkeypatch.setattr(PdfStore, "delete_notebook", fail)
    book.delete_notebook(nb.id)
    assert book.list_notebooks() == []
    text = read_log(config)
    assert "WARNING paperbookai.core" in text and "chroma is unhappy" in text


def test_remove_source_succeeds_when_cleanup_fails(book, config, tmp_path, monkeypatch):
    setup_logging(config.data_dir, "INFO")
    nb = book.create_notebook("A")
    src = seed_source(book, nb, tmp_path)
    monkeypatch.setattr(VectorStore, "delete_source", fail)
    book.remove_source(src.id)
    assert book.list_sources(nb.id) == []
    assert book._files.pdf_ids(nb.id) == set()
    text = read_log(config)
    assert "WARNING paperbookai.core" in text and "chroma is unhappy" in text


def test_close_releases_lock_even_if_db_close_fails(config, monkeypatch):
    book = Paperbook.open(config)
    real_close = book._db.close
    monkeypatch.setattr(book._db, "close", fail)
    with pytest.raises(RuntimeError):
        book.close()
    real_close()
    Paperbook.open(config).close()


def test_sweep_failure_becomes_storage_error_and_releases_lock(config, monkeypatch):
    Paperbook.open(config).close()

    def broken(self):
        raise RuntimeError("chroma index unreadable")

    monkeypatch.setattr(VectorStore, "collection_names", broken)
    with pytest.raises(StorageError, match="chroma index unreadable"):
        Paperbook.open(config)
    monkeypatch.undo()
    Paperbook.open(config).close()


def test_failed_open_releases_lock_even_if_db_close_fails(config, monkeypatch):
    def broken(self):
        raise RuntimeError("sweep failed")

    def failing_close(self):
        raise OSError("close failed")

    monkeypatch.setattr(VectorStore, "collection_names", broken)
    monkeypatch.setattr(Database, "close", failing_close)
    with pytest.raises(OSError, match="close failed"):
        Paperbook.open(config)
    monkeypatch.undo()
    Paperbook.open(config).close()


def test_open_builds_one_client_for_missing_parts(config):
    from paperbookai.llm import FuelixLLM
    from fakes import FakeEmbedder

    book = Paperbook.open(config, embedder=FakeEmbedder())
    client = book._chat
    try:
        assert isinstance(client, FuelixLLM)
        assert book._owned_client is client
        assert not client._anthropic.is_closed()
    finally:
        book.close()
    assert client._anthropic.is_closed() and client._openai.is_closed()
