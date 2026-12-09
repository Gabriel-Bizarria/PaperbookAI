import re
import sqlite3
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from paperbookai.errors import DuplicateNotebookName, StorageError
from paperbookai.models import Citation, Message, Notebook, Source
from paperbookai.storage.db import Database, name_key


def now():
    return datetime.now(UTC).isoformat()


def notebook(name="Physics"):
    nid = uuid4().hex
    return Notebook(id=nid, name=name, embedding_model="text-embedding-3-large",
                    collection=f"nb-{nid}-0000abcd", created_at=now())


def source(nb, sha="aa", skipped=()):
    return Source(id=uuid4().hex, notebook_id=nb.id, kind="pdf", filename="p.pdf",
                  sha256=sha, pages=3, skipped_pages=skipped, created_at=now())


def message(nb, citations=None):
    return Message(id=uuid4().hex, notebook_id=nb.id, role="assistant", text="hi",
                   citations=citations, model="claude-sonnet-5-5", created_at=now())


@pytest.fixture
def db(tmp_path):
    d = Database.open(tmp_path / "paperbook.db")
    yield d
    d.close()


def test_fresh_database_is_version_1(db):
    assert db.schema_version() == 1


def test_reopen_keeps_data_and_version(tmp_path):
    d = Database.open(tmp_path / "x.db")
    nb = notebook()
    d.insert_notebook(nb)
    d.close()
    d = Database.open(tmp_path / "x.db")
    assert d.schema_version() == 1 and d.list_notebooks() == [nb]
    d.close()


def test_newer_schema_is_refused(tmp_path):
    p = tmp_path / "x.db"
    sqlite3.connect(p).execute("PRAGMA user_version = 99").connection.close()
    with pytest.raises(StorageError, match="99"):
        Database.open(p)


def test_name_key_folds_space_case_and_unicode():
    assert name_key("  Ética ") == name_key("ética") == name_key("ÉTICA")


def test_duplicate_name_key_raises(db):
    db.insert_notebook(notebook("Ética"))
    with pytest.raises(DuplicateNotebookName):
        db.insert_notebook(notebook("ética"))


def test_delete_notebook_cascades(db):
    nb = notebook()
    db.insert_notebook(nb)
    src = source(nb)
    db.insert_source(src)
    db.insert_message(message(nb))
    assert db.delete_notebook(nb.id) is True
    assert db.get_source(src.id) is None and db.list_messages(nb.id) == []
    assert db.delete_notebook(nb.id) is False


def test_same_sha_refused_in_notebook_allowed_across(db):
    a, b = notebook("A"), notebook("B")
    db.insert_notebook(a)
    db.insert_notebook(b)
    db.insert_source(source(a, sha="s"))
    db.insert_source(source(b, sha="s"))
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_source(source(a, sha="s"))


def test_skipped_pages_and_citations_round_trip(db):
    nb = notebook()
    db.insert_notebook(nb)
    src = source(nb, skipped=(3, 7))
    db.insert_source(src)
    msg = message(nb, citations=(Citation(src.id, "p.pdf", 1, 2, number=1),))
    db.insert_message(msg)
    assert db.list_sources(nb.id) == [src]
    assert db.list_messages(nb.id) == [msg]


def test_sweep_helpers(db):
    nb = notebook()
    db.insert_notebook(nb)
    src = source(nb)
    db.insert_source(src)
    assert db.notebook_ids() == {nb.id}
    assert db.collections() == {nb.collection}
    assert db.source_ids(nb.id) == {src.id}


def test_corrupt_database_raises_storage_error(tmp_path):
    p = tmp_path / "x.db"
    p.write_bytes(b"this is not a database" * 100)
    with pytest.raises(StorageError, match=re.escape(str(p))):
        Database.open(p)


def test_failing_migration_raises_storage_error(tmp_path, monkeypatch):
    monkeypatch.setattr("paperbookai.storage.db._migrations", lambda: [(1, "CREATE TABLE (;")])
    p = tmp_path / "x.db"
    with pytest.raises(StorageError, match=re.escape(str(p))):
        Database.open(p)
    conn = sqlite3.connect(p)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
    conn.close()


def test_find_source_by_sha256(db):
    a, b = notebook("A"), notebook("B")
    db.insert_notebook(a)
    db.insert_notebook(b)
    src = source(a, sha="abc")
    db.insert_source(src)
    assert db.find_source_by_sha256(a.id, "abc") == src
    assert db.find_source_by_sha256(b.id, "abc") is None
    assert db.find_source_by_sha256(a.id, "zzz") is None


def _two_sources(db):
    nb = notebook()
    db.insert_notebook(nb)
    s1, s2 = source(nb, sha="1"), source(nb, sha="2", skipped=(2,))
    db.insert_source(s1)
    db.insert_source(s2)
    return nb, s1, s2


def test_swap_index_updates_notebook_and_sources(db):
    nb, s1, s2 = _two_sources(db)
    db.swap_index(nb.id, "nb-new", "text-embedding-3-small",
                  {s1.id: (9, (1, 4)), s2.id: (5, ())})
    got = db.get_notebook(nb.id)
    assert got.collection == "nb-new" and got.embedding_model == "text-embedding-3-small"
    assert (db.get_source(s1.id).pages, db.get_source(s1.id).skipped_pages) == (9, (1, 4))
    assert (db.get_source(s2.id).pages, db.get_source(s2.id).skipped_pages) == (5, ())


def test_swap_index_rolls_back_on_unknown_source(db):
    nb, s1, s2 = _two_sources(db)
    with pytest.raises(StorageError):
        db.swap_index(nb.id, "nb-new", "m", {s1.id: (9, ()), "f" * 32: (1, ())})
    assert db.get_notebook(nb.id) == nb
    assert db.get_source(s1.id) == s1 and db.get_source(s2.id) == s2


def test_swap_index_rolls_back_on_forced_failure(db, monkeypatch):
    nb, s1, s2 = _two_sources(db)
    real = db._conn

    class Failing:
        def __init__(self):
            self.updates = 0

        def execute(self, sql, *args):
            if sql.lstrip().startswith("UPDATE source"):
                self.updates += 1
                if self.updates == 2:
                    raise sqlite3.OperationalError("boom")
            return real.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(real, name)

    monkeypatch.setattr(db, "_conn", Failing())
    with pytest.raises(sqlite3.OperationalError):
        db.swap_index(nb.id, "nb-new", "m", {s1.id: (9, ()), s2.id: (8, ())})
    monkeypatch.setattr(db, "_conn", real)
    assert db.get_notebook(nb.id) == nb
    assert db.get_source(s1.id) == s1 and db.get_source(s2.id) == s2


def exchange(nb, created_at=None):
    ts = created_at or now()
    q = Message(id=uuid4().hex, notebook_id=nb.id, role="user", text="q",
                citations=None, model=None, created_at=ts)
    a = Message(id=uuid4().hex, notebook_id=nb.id, role="assistant", text="a",
                citations=(), model="claude-sonnet-5-5", created_at=ts)
    return q, a


def test_insert_exchange_saves_both_in_order(db):
    nb = notebook()
    db.insert_notebook(nb)
    q, a = exchange(nb)
    db.insert_exchange(q, a)
    assert db.list_messages(nb.id) == [q, a]


def test_insert_exchange_is_all_or_nothing(db):
    nb = notebook()
    db.insert_notebook(nb)
    q, a = exchange(nb)
    a = Message(q.id, a.notebook_id, a.role, a.text, a.citations, a.model, a.created_at)
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_exchange(q, a)
    assert db.list_messages(nb.id) == []


def test_exchanges_with_equal_timestamps_keep_order(db):
    nb = notebook()
    db.insert_notebook(nb)
    ts = now()
    q1, a1 = exchange(nb, ts)
    q2, a2 = exchange(nb, ts)
    db.insert_exchange(q1, a1)
    db.insert_exchange(q2, a2)
    assert db.list_messages(nb.id) == [q1, a1, q2, a2]
