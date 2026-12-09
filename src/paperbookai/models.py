from dataclasses import dataclass
from enum import StrEnum

"""Plain data classes shared by the core library and the CLI."""

# Model to process the text and return the embeddings.
EMBEDDING_MODEL = "text-embedding-3-large"
# This model is used to embed text into a vector space for similarity search.   
REWRITE_MODEL = "claude-haiku-5-5"
# This model is used to answer the user questions.
ANSWER_MODEL = "claude-sonnet-5-5"
# This value is related to how many chunks of text are retrieved from the vector store to answer a question. 
TOP_K = 5
HISTORY_TURNS = 3
NOT_FOUND_CUTOFF = 0.25
NOT_FOUND_REPLY = "not found in this notebook"
REWRITE_MAX_TOKENS = 300
ANSWER_MAX_TOKENS = 2048

REWRITE_SYSTEM = (
    "Rewrite the user's latest question into one that stands on its own. "
    "Use the earlier conversation only to resolve references such as pronouns "
    "and phrases like 'the second paper'. Keep the question's language. "
    "Output only the standalone question, with no preface or explanation."
)


ANSWER_SYSTEM = f"""\
You answer questions about a notebook of documents. You get numbered \
excerpts, each starting with a marker such as [S1], then the file name and pages.

Rules:
- Answer only from the excerpts. Do not use outside knowledge.
- Cite every claim with one or more markers placed right after it, for example \
[S2] or [S1][S3]. Use only the markers of the excerpts you were given, exactly \
in the form [S<number>].
- If the excerpts do not contain the answer, reply exactly "{NOT_FOUND_REPLY}" \
and nothing else. Keep that phrase in English.
- Otherwise answer in the language of the question.

Examples:

Excerpts:

[S1] sensor-guide.pdf, page 3
The Falcon-9 sensor samples at 40 Hz and keeps readings in a ring buffer of 512 entries.

[S2] sensor-guide.pdf, page 4
Calibration must be repeated every 6 months, or after any firmware update.

Question: How often must the sensor be calibrated?
Answer: Calibration must be repeated every 6 months, and also after any firmware update [S2].

Question: What is the sampling rate and how big is the buffer?
Answer: The sensor samples at 40 Hz [S1] and keeps readings in a ring buffer of 512 entries [S1].

Question: How much does the sensor cost?
Answer: {NOT_FOUND_REPLY}"""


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
