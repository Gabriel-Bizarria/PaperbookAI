import os
from uuid import uuid4

import pytest

from paperbookai.storage.files import PdfStore

NB = uuid4().hex
S1 = uuid4().hex
S2 = uuid4().hex


@pytest.fixture
def pdf():
    return b"%PDF-1.4 test"


def test_save_copies_to_notebook_and_source(tmp_path, pdf):
    store = PdfStore(tmp_path / "files")
    out = store.save(NB, S1, pdf)
    assert out == tmp_path / "files" / NB / f"{S1}.pdf" and out.read_bytes() == b"%PDF-1.4 test"
    assert store.pdf_ids(NB) == {S1} and store.notebook_ids() == {NB}


def test_failed_save_leaves_nothing(tmp_path, pdf, monkeypatch):
    store = PdfStore(tmp_path / "files")

    def fail(*a):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        store.save(NB, S1, pdf)
    assert list((tmp_path / "files" / NB).iterdir()) == []


def test_temp_files_are_listed_apart_from_pdfs(tmp_path, pdf):
    store = PdfStore(tmp_path / "files")
    store.save(NB, S1, pdf)
    (tmp_path / "files" / NB / f".{S2}.pdf.tmp").write_bytes(b"half")
    assert store.pdf_ids(NB) == {S1}
    assert [p.name for p in store.temp_files()] == [f".{S2}.pdf.tmp"]


def test_deletes_are_idempotent(tmp_path, pdf):
    store = PdfStore(tmp_path / "files")
    store.save(NB, S1, pdf)
    store.delete_pdf(NB, S1)
    store.delete_pdf(NB, S1)
    store.delete_notebook(NB)
    store.delete_notebook(NB)
    assert store.notebook_ids() == set()


def test_missing_root_and_notebook_are_empty(tmp_path):
    store = PdfStore(tmp_path / "nope")
    assert store.notebook_ids() == set()
    assert store.pdf_ids(NB) == set()
    assert store.temp_files() == []


def test_listings_ignore_names_not_in_app_format(tmp_path, pdf):
    root = tmp_path / "files"
    store = PdfStore(root)
    store.save(NB, S1, pdf)
    (root / "taxes-2025").mkdir()
    (root / uuid4().hex.upper()).mkdir()  # wrong case
    (root / "notes.txt").write_text("x")
    for name in ("mine.pdf", ".mine.pdf.tmp", f"{S2}.PDF", f"{S2}.pdf.bak", f".{S2}.pdf.tmp.old"):
        (root / NB / name).write_bytes(b"x")
    assert store.notebook_ids() == {NB}
    assert store.pdf_ids(NB) == {S1}
    assert store.temp_files() == []
    assert len(list((root / NB).iterdir())) == 6


def test_delete_notebook_reports_a_failed_removal(tmp_path, pdf, monkeypatch):
    store = PdfStore(tmp_path / "files")
    store.save(NB, S1, pdf)

    def broken(path):
        raise PermissionError("locked")

    monkeypatch.setattr("paperbookai.storage.files.shutil.rmtree", broken)
    with pytest.raises(PermissionError):
        store.delete_notebook(NB)


def test_delete_notebook_refuses_non_ids(tmp_path):
    store = PdfStore(tmp_path / "files")
    (tmp_path / "files" / "taxes-2025").mkdir(parents=True)
    for bad in ("", ".", "..", "taxes-2025"):
        with pytest.raises(ValueError):
            store.delete_notebook(bad)
    assert (tmp_path / "files" / "taxes-2025").is_dir()


def test_save_writes_bytes(tmp_path):
    store = PdfStore(tmp_path / "files")
    out = store.save(NB, S1, b"%PDF-1.7 \x00\xff bytes")
    assert out.read_bytes() == b"%PDF-1.7 \x00\xff bytes"


def test_save_refuses_bad_ids(tmp_path):
    root = tmp_path / "files"
    store = PdfStore(root)
    with pytest.raises(ValueError):
        store.save("../x", S1, b"%PDF")
    with pytest.raises(ValueError):
        store.save(NB, "a/b", b"%PDF")
    assert not root.exists() or list(root.rglob("*")) == []
    assert not (tmp_path / "x").exists()
