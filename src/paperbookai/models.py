"""Plain data classes shared by the core library and the CLI."""

from dataclasses import dataclass
from enum import StrEnum

EMBEDDING_MODEL = "text-embedding-3-large"


class IngestStage(StrEnum):
    READING = "reading"
    EXTRACTING = "extracting"
    EMBEDDING = "embedding"
    SAVING = "saving"


@dataclass(frozen=True)
class Notebook:
    id: str
    name: str
    embedding_model: str
    collection: str
    created_at: str


@dataclass(frozen=True)
class Source:
    id: str
    notebook_id: str
    kind: str
    filename: str
    sha256: str
    pages: int
    skipped_pages: tuple[int, ...]
    created_at: str


@dataclass(frozen=True)
class Citation:
    source_id: str
    filename: str
    page_start: int
    page_end: int
    number: int


@dataclass(frozen=True)
class Message:
    id: str
    notebook_id: str
    role: str
    text: str
    citations: tuple[Citation, ...] | None
    model: str | None
    created_at: str


@dataclass(frozen=True)
class AddResult:
    source: Source
    skipped_pages: tuple[int, ...]


@dataclass(frozen=True)
class ReindexProgress:
    done: int
    total: int
    filename: str


@dataclass(frozen=True)
class ReindexResult:
    sources: int
    chunks: int
    # Source id -> skipped page numbers; holds only sources that have skipped pages.
    skipped_pages: dict[str, tuple[int, ...]]
