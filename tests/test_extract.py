import hashlib
import warnings
from pathlib import Path

import pymupdf
import pymupdf4llm  # type: ignore[import-untyped]
import pytest

from paperbookai.errors import InvalidPdf, NoTextInPdf
from paperbookai.ingest import extract_pages, keep_pages, read_pdf

PDF_DIR = Path(__file__).parent / "data" / "pdfs"
REAL_PDFS = {
    "attention_is_all_you_need_article.pdf": 11,
    "comprehensive_overview_of_llms.pdf": 47,
}


def make_pdf(texts: list[str], **save_args) -> bytes:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 770), text)
    return doc.tobytes(**save_args)


@pytest.fixture(scope="module")
def real_extractions() -> dict[str, list[str]]:
    return {
        name: extract_pages((PDF_DIR / name).read_bytes(), name) for name in REAL_PDFS
    }


def test_read_pdf_hashes_bytes(tmp_path):
    path = tmp_path / "paper.pdf"
    path.write_bytes(make_pdf(["hello"]))
    result = read_pdf(path)
    assert result.data == path.read_bytes()
    assert result.sha256 == hashlib.sha256(result.data).hexdigest()
    assert result.filename == "paper.pdf"


def test_read_pdf_missing_path(tmp_path):
    with pytest.raises(InvalidPdf):
        read_pdf(tmp_path / "nope.pdf")


def test_read_pdf_directory(tmp_path):
    with pytest.raises(InvalidPdf):
        read_pdf(tmp_path)


@pytest.mark.parametrize("data", [b"hello world", b""])
def test_extract_rejects_non_pdf(data):
    with pytest.raises(InvalidPdf):
        extract_pages(data, "bad.pdf")


def test_extract_rejects_encrypted():
    data = make_pdf(
        ["secret"], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o"
    )
    with pytest.raises(InvalidPdf):
        extract_pages(data, "locked.pdf")


def test_extract_one_text_per_page():
    texts = extract_pages(
        make_pdf(["alpha page one", "bravo page two", "charlie page three"]), "p.pdf"
    )
    assert len(texts) == 3
    assert "bravo" in texts[1]
    assert "bravo" not in texts[0]


@pytest.mark.parametrize("name,count", REAL_PDFS.items())
def test_page_number_metadata_matches_position(name, count, real_extractions):
    path = PDF_DIR / name
    with pymupdf.open(path) as doc:
        assert doc.page_count == count
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False)
    assert isinstance(chunks, list)  # page_chunks=True gives one dict per page
    for index, chunk in enumerate(chunks):
        assert chunk["metadata"]["page_number"] == index + 1
    assert len(real_extractions[name]) == count


def test_keep_pages_threshold():
    kept_text = "  " + "y" * 100 + "\n"
    kept, skipped = keep_pages(["x" * 99, kept_text, ""], "a.pdf")
    assert kept == [(2, kept_text)]
    assert skipped == (1, 3)


def test_keep_pages_all_empty_raises():
    with pytest.raises(NoTextInPdf, match="scan.pdf"):
        keep_pages(["", " " * 500, "a" * 99], "scan.pdf")


def test_extraction_prints_nothing(capfd):
    for name in REAL_PDFS:
        extract_pages((PDF_DIR / name).read_bytes(), name)
    locked = make_pdf(
        ["secret"], encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o"
    )
    with pytest.raises(InvalidPdf):
        extract_pages(locked, "locked.pdf")
    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_extract_wraps_conversion_failure(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(pymupdf4llm, "to_markdown", boom)
    with pytest.raises(InvalidPdf, match="p.pdf") as info:
        extract_pages(make_pdf(["hello"]), "p.pdf")
    assert isinstance(info.value.__cause__, RuntimeError)


def test_extract_rejects_dropped_page(monkeypatch):
    real = pymupdf4llm.to_markdown

    def one_too_few(*args, **kwargs):
        return real(*args, **kwargs)[:-1]

    monkeypatch.setattr(pymupdf4llm, "to_markdown", one_too_few)
    with pytest.raises(InvalidPdf, match="p.pdf"):
        extract_pages(make_pdf(["hello", "world", "again"]), "p.pdf")
