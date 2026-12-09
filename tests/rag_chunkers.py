"""Chunking strategies the RAG evaluation compares against the app's own `chunk_pages`.

`section_chunks` splits at Markdown headings first, then cuts any section longer than
`size` tokens into windows with overlap. It exists only to measure; the app does not use it.
"""

import re
from collections.abc import Sequence

from paperbookai.ingest import TextChunk
from paperbookai.tokens import count_tokens, decode, encode

OVERLAP = 50
MIN_SECTION_TOKENS = 100
_HEADING = re.compile(r"(?m)^(?=#{1,6} )")


def section_chunks(
    pages: Sequence[tuple[int, str]],
    size: int,
    overlap: int = OVERLAP,
    min_tokens: int = MIN_SECTION_TOKENS,
    heading_prefix: bool = False,
) -> list[TextChunk]:
    sections = _sections(pages, min_tokens)
    chunks: list[TextChunk] = []
    for heading, pieces in sections:
        tokens: list[int] = []
        token_pages: list[int] = []
        for index, (page, text) in enumerate(pieces):
            part = (encode("\n\n") if index else []) + encode(text)
            tokens.extend(part)
            token_pages.extend([page] * len(part))

        step = size - overlap
        for start in range(0, len(tokens), step):
            end = min(start + size, len(tokens))
            text = decode(tokens[start:end])
            if heading_prefix and heading and start > 0:
                text = f"{heading}\n\n{text}"
            chunks.append(TextChunk(text=text, page_start=token_pages[start],
                                    page_end=token_pages[end - 1]))
            if end == len(tokens):
                break
    return chunks


def _sections(
    pages: Sequence[tuple[int, str]], min_tokens: int
) -> list[tuple[str, list[tuple[int, str]]]]:
    """Sections as `(heading line, [(page, text), ...])`.

    A heading starts a new section only when the section so far has at least `min_tokens`
    tokens, so a tiny section is merged into the one after it.
    """
    sections: list[tuple[str, list[tuple[int, str]]]] = []
    current: list[tuple[int, str]] = []
    heading = ""
    size = 0
    for page, text in pages:
        for piece in _HEADING.split(text):
            if not piece.strip():
                continue
            if piece.startswith("#") and current and size >= min_tokens:
                sections.append((heading, current))
                current, size, heading = [], 0, ""
            if piece.startswith("#") and not heading:
                heading = piece.splitlines()[0].strip()
            current.append((page, piece))
            size += count_tokens(piece)
    if current:
        sections.append((heading, current))
    return sections
