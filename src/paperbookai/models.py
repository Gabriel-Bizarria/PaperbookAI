from dataclasses import dataclass
from enum import StrEnum

"""Plain data classes shared by the core library and the CLI."""

EMBEDDING_MODEL = "text-embedding-3-large"
REWRITE_MODEL = "claude-haiku-5-5"
ANSWER_MODEL = "claude-sonnet-5-5"
TOP_K = 5
HISTORY_TURNS = 3
# Placeholder until a baseline run sets the real cutoff.
NOT_FOUND_CUTOFF = 0.20
NOT_FOUND_REPLY = "not found in this notebook"
REWRITE_MAX_TOKENS = 300
ANSWER_MAX_TOKENS = 2048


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


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class AnswerSources:
    citations: tuple[Citation, ...]
    uncited: bool


@dataclass(frozen=True)
class AnswerDone:
    message: Message


AnswerEvent = TextDelta | AnswerSources | AnswerDone
