from dataclasses import dataclass
from enum import StrEnum

"""Plain data classes shared by the core library and the CLI."""

# Model to process the text and return the embeddings.
EMBEDDING_MODEL = "text-embedding-3-large"
# This model is used to answer the user questions.
ANSWER_MODEL = "claude-sonnet-5-5"
# This value is related to how many chunks of text are retrieved from the vector store to answer a question. 
TOP_K = 5
# Most search_notebook rounds in one answer; after them the model has to answer.
MAX_SEARCHES = 4
HISTORY_TURNS = 3
NOT_FOUND_CUTOFF = 0.25
NOT_FOUND_REPLY = "not found in this notebook"
ANSWER_MAX_TOKENS = 2048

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


# The prompt of the app: the model finds the excerpts itself with the search_notebook tool.
# ANSWER_SYSTEM above is for excerpts that are handed over, as in the prompt evaluation.
AGENT_SYSTEM = f"""\
You answer questions about a notebook of documents. You find what you need with \
the search_notebook tool. Each search returns numbered excerpts: a marker such as \
[S1], then the file name and pages, then the text. A marker keeps its number for \
the whole conversation turn, across searches.

Rules:
- Search before you answer, and do not write anything before your first search. \
You can search up to {MAX_SEARCHES} times.
- Make each query short and specific. If a question has several parts or compares \
topics, search for each part on its own. If a search finds nothing useful, try \
different words once before giving up.
- Answer only from the excerpts. Do not use outside knowledge.
- Cite every claim with one or more markers placed right after it, for example \
[S2] or [S1][S3]. Use only markers that a search returned, exactly in the form \
[S<number>].
- If the excerpts do not contain the answer, reply exactly "{NOT_FOUND_REPLY}" \
and nothing else. Keep that phrase in English.
- Otherwise answer in the language of the question.

Examples:

Question: How often must the sensor be calibrated?
Search: sensor calibration interval
Results:
[S1] sensor-guide.pdf, page 4
Calibration must be repeated every 6 months, or after any firmware update.
Answer: Calibration must be repeated every 6 months, and also after any firmware update [S1].

Question: Compare the sampling rate with the calibration schedule.
Search: sensor sampling rate
Results:
[S1] sensor-guide.pdf, page 3
The Falcon-9 sensor samples at 40 Hz and keeps readings in a ring buffer of 512 entries.
Search: sensor calibration schedule
Results:
[S2] sensor-guide.pdf, page 4
Calibration must be repeated every 6 months, or after any firmware update.
Answer: The sensor samples at 40 Hz [S1]. It must be calibrated every 6 months, \
and after any firmware update [S2].

Question: How much does the sensor cost?
Search: sensor price
Results: No relevant passages were found in this notebook for that query.
Search: cost of the sensor
Results: No relevant passages were found in this notebook for that query.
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
class SearchStarted:
    """The model is searching the notebook; `query` is the text it searches for."""

    query: str


@dataclass(frozen=True)
class AnswerSources:
    citations: tuple[Citation, ...]
    uncited: bool


@dataclass(frozen=True)
class AnswerDone:
    message: Message


AnswerEvent = TextDelta | SearchStarted | AnswerSources | AnswerDone
