import logging
import shutil
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pymupdf
import pytest
from fakes import FakeEmbedder

from paperbookai.config import AppConfig, FuelixConfig
from paperbookai.core import Paperbook
from paperbookai.errors import DuplicateSource, NoTextInPdf, NotebookNotFound, ReindexNeeded
from paperbookai.llm import FuelixError, FuelixLLM
from paperbookai.models import IngestStage, Notebook

PDFS = Path(__file__).parent / "data" / "pdfs"
ATTN = PDFS / "attention_is_all_you_need_article.pdf"
LLMS = PDFS / "comprehensive_overview_of_llms.pdf"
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
def nb(book):
    return book.create_notebook("Papers")


def all_chunks(book, nb):
    return book._vectors.query(nb.collection, [1.0] * 8, 10_000)


def assert_nothing_left(book, nb):
    assert book.list_sources(nb.id) == []
    assert book._files.pdf_ids(nb.id) == set()
    assert book._vectors.source_ids(nb.collection) == set()
    assert not list(book._files.root.rglob("*.pdf.tmp"))


def test_add_pdf_ingests_attention_paper(book, nb):
    result = book.add_pdf(nb.id, ATTN)
    src = result.source
    assert src.pages == 11 and src.kind == "pdf"
    assert src.filename == "attention_is_all_you_need_article.pdf"
    assert book.list_sources(nb.id) == [src]
    assert book._files.path(nb.id, src.id).read_bytes() == ATTN.read_bytes()
    assert book._vectors.source_ids(nb.collection) == {src.id}
    chunks = all_chunks(book, nb)
    assert chunks
    assert all(1 <= c.page_start <= c.page_end <= 11 for c in chunks)
    assert {c.id for c in chunks} == {f"{src.id}:{n}" for n in range(len(chunks))}
    assert any("dispensing with recurrence" in c.text and c.page_start == 1 for c in chunks)


@pytest.fixture(scope="module")
def llms_ingested(tmp_path_factory):
    cfg = AppConfig(fuelix=FuelixConfig(api_key="k", base_url="https://fx.test"),
                    data_dir=tmp_path_factory.mktemp("llms") / "pb", log_level="INFO")
    with Paperbook.open(cfg, embedder=FakeEmbedder()) as b:
        nb = b.create_notebook("Big")
        result = b.add_pdf(nb.id, LLMS)
        yield b, nb, result


def test_add_pdf_ingests_overview_paper(llms_ingested):
    b, nb, result = llms_ingested
    assert result.source.pages == 47
    chunks = all_chunks(b, nb)
    assert chunks and all(1 <= c.page_start <= c.page_end <= 47 for c in chunks)


def test_add_pdf_reports_stages(book, nb, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    seen = []
    book.add_pdf(nb.id, pdf, seen.append)
    assert seen == [IngestStage.READING, IngestStage.EXTRACTING,
                    IngestStage.EMBEDDING, IngestStage.SAVING]


def test_add_pdf_skipped_pages_reported(book, nb, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT, "", TEXT + "more"])
    result = book.add_pdf(nb.id, pdf)
    assert result.skipped_pages == (2,)
    assert result.source.skipped_pages == (2,)
    assert book.list_sources(nb.id)[0].skipped_pages == (2,)


def test_add_pdf_no_text_rejected_leaves_nothing(book, nb, fake, tmp_path):
    pdf = make_pdf(tmp_path / "blank.pdf", ["", ""])
    with pytest.raises(NoTextInPdf):
        book.add_pdf(nb.id, pdf)
    assert fake.calls == []
    assert_nothing_left(book, nb)


def test_add_pdf_duplicate_refused(book, nb, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    book.add_pdf(nb.id, pdf)
    with pytest.raises(DuplicateSource):
        book.add_pdf(nb.id, pdf)


def test_add_pdf_duplicate_under_other_name_names_first(book, nb, fake, tmp_path):
    first = make_pdf(tmp_path / "first.pdf", [TEXT])
    copy = tmp_path / "renamed.pdf"
    shutil.copy(first, copy)
    book.add_pdf(nb.id, first)
    calls = len(fake.calls)
    with pytest.raises(DuplicateSource, match="first.pdf"):
        book.add_pdf(nb.id, copy)
    assert len(fake.calls) == calls


def test_add_pdf_same_file_other_notebook_ok(book, nb, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    other = book.create_notebook("Other")
    book.add_pdf(nb.id, pdf)
    book.add_pdf(other.id, pdf)
    assert len(book.list_sources(other.id)) == 1


def test_add_pdf_unicode_upper_extension(book, nb, tmp_path):
    pdf = make_pdf(tmp_path / "Ética paper.PDF", [TEXT])
    assert book.add_pdf(nb.id, pdf).source.filename == "Ética paper.PDF"


def test_add_pdf_model_mismatch_refused(book, tmp_path):
    old = Notebook(id=uuid4().hex, name="Old", embedding_model="old-model",
                   collection=f"nb-{uuid4().hex}-abcd1234",
                   created_at=datetime.now(UTC).isoformat())
    book._db.insert_notebook(old)
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    with pytest.raises(ReindexNeeded, match="old-model") as info:
        book.add_pdf(old.id, pdf)
    assert "/reindex" in str(info.value)


def test_add_pdf_unknown_notebook(book, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    with pytest.raises(NotebookNotFound):
        book.add_pdf("nope", pdf)


def _raiser(exc):
    def raise_it(*args, **kwargs):
        raise exc
    return raise_it


FAILURES = {
    "embed-fuelix": lambda b, f, mp: mp.setattr(f, "fail_on_call", 1),
    "embed-ctrl-c": lambda b, f, mp: (mp.setattr(f, "fail_on_call", 1),
                                      mp.setattr(f, "error", KeyboardInterrupt())),
    "save-oserror": lambda b, f, mp: mp.setattr(b._files, "save", _raiser(OSError("disk full"))),
    "vectors-runtime": lambda b, f, mp: mp.setattr(b._vectors, "add", _raiser(RuntimeError("boom"))),
    "vectors-ctrl-c": lambda b, f, mp: mp.setattr(b._vectors, "add", _raiser(KeyboardInterrupt())),
    "insert-sqlite": lambda b, f, mp: mp.setattr(
        b._db, "insert_source", _raiser(sqlite3.OperationalError("locked"))),
}
EXPECTED = {
    "embed-fuelix": FuelixError, "embed-ctrl-c": KeyboardInterrupt, "save-oserror": OSError,
    "vectors-runtime": RuntimeError, "vectors-ctrl-c": KeyboardInterrupt,
    "insert-sqlite": sqlite3.OperationalError,
}


@pytest.mark.parametrize("case", list(FAILURES))
def test_add_pdf_failure_leaves_nothing(case, book, nb, fake, config, tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    FAILURES[case](book, fake, monkeypatch)
    with pytest.raises(EXPECTED[case]):
        book.add_pdf(nb.id, pdf)
    monkeypatch.undo()
    assert book.list_sources(nb.id) == []
    assert book._files.pdf_ids(nb.id) == set()
    assert book._vectors.source_ids(nb.collection) == set()
    assert not list((config.data_dir / "files").rglob("*.pdf.tmp"))
    book.close()
    with Paperbook.open(config, embedder=FakeEmbedder()) as again:
        assert again.startup_warnings == ()


def test_add_pdf_ctrl_c_just_after_commit_leaves_nothing(book, nb, config, tmp_path, monkeypatch):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    real = book._db.insert_source

    def commit_then_interrupt(source):
        real(source)  # the row is committed (autocommit) ...
        raise KeyboardInterrupt  # ... and then Ctrl+C lands

    monkeypatch.setattr(book._db, "insert_source", commit_then_interrupt)
    with pytest.raises(KeyboardInterrupt):
        book.add_pdf(nb.id, pdf)
    monkeypatch.undo()
    assert_nothing_left(book, nb)
    book.close()
    with Paperbook.open(config, embedder=FakeEmbedder()) as again:
        assert again.startup_warnings == ()


def test_add_pdf_logs_one_info_line_without_text(book, nb, tmp_path, caplog):
    pdf = make_pdf(tmp_path / "a.pdf", [TEXT])
    with caplog.at_level(logging.INFO):
        result = book.add_pdf(nb.id, pdf)
    lines = [r for r in caplog.records
             if r.name == "paperbookai.core" and r.levelno == logging.INFO]
    assert len(lines) == 1
    n = len(all_chunks(book, nb))
    assert result.source.id in lines[0].getMessage()
    assert f"{n} chunks" in lines[0].getMessage()
    assert not any("quick brown fox" in r.getMessage() for r in caplog.records
                   if r.levelno >= logging.INFO)


def test_open_builds_and_closes_fuelix_client(config, monkeypatch):
    closed = []
    monkeypatch.setattr(FuelixLLM, "close", lambda self: closed.append(self))
    book = Paperbook.open(config)
    assert isinstance(book._embedder, FuelixLLM)
    book.close()
    assert closed == [book._embedder]


def test_open_does_not_close_passed_embedder(config):
    fake = FakeEmbedder()
    setattr(fake, "close", lambda: pytest.fail("closed"))
    Paperbook.open(config, embedder=fake).close()
