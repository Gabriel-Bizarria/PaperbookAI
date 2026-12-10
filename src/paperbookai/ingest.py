"""Ingest pipeline: extract PDF pages, drop empty ones, chunk, check embeddings, prepare."""

import hashlib
import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
with warnings.catch_warnings():
    # PyMuPDF's SWIG module warns on import; under `-W error` that segfaults.
    warnings.simplefilter("ignore")
    import pymupdf
    import pymupdf4llm  # type: ignore[import-untyped]
from paperbookai.errors import IngestError, InvalidPdf, NoTextInPdf
from paperbookai.llm import EmbeddingResult
from paperbookai.models import IngestStage
from paperbookai.tokens import decode, encode

pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

log = logging.getLogger("paperbookai.ingest")

EMPTY_PAGE_CHARS = 100
CHUNK_TOKENS = 350
CHUNK_OVERLAP = 50

@dataclass(frozen=True)
class TextChunk:
    text: str
    page_start: int
    page_end: int


def chunk_pages(pages: Sequence[tuple[int, str]]) -> list[TextChunk]:
    """Split `(page_number, text)` pages into overlapping token windows.

    Pages are joined with a "\\n\\n" separator that counts as part of the
    following page. Each chunk records the pages of its first and last token.
    """
    separator = encode("\n\n")
    tokens: list[int] = []
    token_pages: list[int] = []
    for index, (number, text) in enumerate(pages):
        page_tokens = (separator if index else []) + encode(text)
        tokens.extend(page_tokens)
        token_pages.extend([number] * len(page_tokens))

    step = CHUNK_TOKENS - CHUNK_OVERLAP
    chunks: list[TextChunk] = []
    for start in range(0, len(tokens), step):
        end = min(start + CHUNK_TOKENS, len(tokens))
        chunks.append(
            TextChunk(
                text=decode(tokens[start:end]),
                page_start=token_pages[start],
                page_end=token_pages[end - 1],
            )
        )
        if end == len(tokens):
            break
    return chunks


@dataclass(frozen=True)
class PdfData:
    data: bytes
    sha256: str
    filename: str


def read_pdf(path: Path) -> PdfData:
    """Read a PDF file once and return its bytes, sha256 and file name."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise InvalidPdf(f"Cannot read {path.name}: {exc.strerror or exc}.") from exc
    return PdfData(
        data=data, sha256=hashlib.sha256(data).hexdigest(), filename=path.name
    )


def extract_pages(data: bytes, filename: str) -> list[str]:
    """Return Markdown for every page; index `i` is page `i + 1`."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        raise InvalidPdf(f"{filename} is not a readable PDF.") from exc
    try:
        if doc.needs_pass:
            raise InvalidPdf(f"{filename} needs a password; encrypted PDFs are not supported.")
        if doc.page_count == 0:
            raise InvalidPdf(f"{filename} has no pages.")
        with warnings.catch_warnings():
            # Lazy native imports inside PyMuPDF warn and segfault under `-W error`.
            warnings.simplefilter("ignore")
            try:
                chunks = pymupdf4llm.to_markdown(doc, page_chunks=True, use_ocr=False)
            except Exception as exc:
                raise InvalidPdf(f"{filename} could not be converted to text.") from exc
        if not isinstance(chunks, list):
            raise InvalidPdf(f"{filename} could not be converted to text.")
        if len(chunks) != doc.page_count:
            raise InvalidPdf(
                f"{filename} could not be converted to text: got {len(chunks)} pages "
                f"for {doc.page_count}."
            )
        return [chunk["text"] for chunk in chunks]
    finally:
        notes = pymupdf.TOOLS.mupdf_warnings()
        if notes:
            log.debug("MuPDF warnings for %s: %s", filename, notes)
        doc.close()


def keep_pages(
    texts: Sequence[str], filename: str
) -> tuple[list[tuple[int, str]], tuple[int, ...]]:
    """Split pages into kept `(page_number, text)` pairs and skipped page numbers."""
    kept: list[tuple[int, str]] = []
    skipped: list[int] = []
    for number, text in enumerate(texts, start=1):
        if len(text.strip()) < EMPTY_PAGE_CHARS:
            skipped.append(number)
        else:
            kept.append((number, text))
    if not kept:
        raise NoTextInPdf(
            f"No extractable text in {filename}; scanned PDFs are not supported."
        )
    return kept, tuple(skipped)


class Embedder(Protocol):
    def embed(self, model: str, inputs: list[str]) -> EmbeddingResult: ...


def embed_chunks(
    embedder: Embedder, model: str, chunks: Sequence[TextChunk]
) -> list[list[float]]:
    """Embed every chunk; check one vector per chunk, all of one non-zero length."""
    if not chunks:
        return []
    result = embedder.embed(model, [chunk.text for chunk in chunks])
    if result.model != model:
        log.warning(
            "Embedding model mismatch: asked for %s, Fuel iX used %s", model, result.model
        )
    vectors = result.vectors
    if len(vectors) != len(chunks):
        raise IngestError(
            f"The embedding service returned {len(vectors)} vectors for {len(chunks)} chunks."
        )
    dims = len(vectors[0])
    if dims == 0 or any(len(vector) != dims for vector in vectors):
        raise IngestError(
            "The embedding service returned empty or uneven vectors."
        )
    return vectors


@dataclass(frozen=True)
class Prepared:
    page_count: int
    skipped_pages: tuple[int, ...]
    chunks: list[TextChunk]
    vectors: list[list[float]]


def prepare(
    data: bytes,
    filename: str,
    embedder: Embedder,
    model: str,
    on_stage: Callable[[IngestStage], None] | None = None,
) -> Prepared:
    """Extract, chunk and embed a PDF in memory; nothing is written anywhere."""
    if on_stage:
        on_stage(IngestStage.EXTRACTING)
    texts = extract_pages(data, filename)
    kept, skipped = keep_pages(texts, filename)
    chunks = chunk_pages(kept)
    if on_stage:
        on_stage(IngestStage.EMBEDDING)
    vectors = embed_chunks(embedder, model, chunks)
    return Prepared(
        page_count=len(texts), skipped_pages=skipped, chunks=chunks, vectors=vectors
    )
