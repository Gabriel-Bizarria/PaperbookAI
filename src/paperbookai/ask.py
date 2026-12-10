import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol
from paperbookai.models import (
    AGENT_SYSTEM,
    ANSWER_SYSTEM,
    HISTORY_TURNS,
    NOT_FOUND_CUTOFF,
    NOT_FOUND_REPLY,
    Citation,
    Message,
)
from paperbookai.storage.vectors import ChunkHit

"""Ask flow, pure parts: prompt builders and the citation-marker reader."""

Turn = tuple[str, str]  # a question and its answer

# One marker group: [S2], [s2], [S1, S3]. Adjacent groups ([S1][S3]) match separately.
_MARKER_GROUP = re.compile(r"\[\s*S\s*\d+(?:\s*,\s*S\s*\d+)*\s*\]", re.IGNORECASE)
_MARKER_WITH_BLANKS = re.compile(r"[ \t]*" + _MARKER_GROUP.pattern, re.IGNORECASE)
_MARKER_NUMBER = re.compile(r"S\s*(\d+)", re.IGNORECASE)


class ChatMessages(Protocol):
    """`messages.create` and `messages.stream`, shaped like the Anthropic SDK's.

    `create` returns a reply (`content`, `stop_reason`, `model`). `stream` is a context
    manager yielding an object with `text_stream` and `get_final_message()`.
    """

    def create(self, **kwargs: Any) -> Any: ...

    def stream(self, **kwargs: Any) -> AbstractContextManager[Any]: ...


class ChatClient(Protocol):
    """What the ask flow needs from a chat client, such as `llm.FuelixLLM`."""

    @property
    def messages(self) -> ChatMessages: ...


def strip_markers(text: str) -> str:
    """Remove every [S...] marker group, with the blanks before it."""
    return _MARKER_WITH_BLANKS.sub("", text).strip()


class SeenChunks:
    """The chunks shown to the model in one answer, numbered in the order first seen.

    Several searches can feed one answer, so a chunk's `[S<n>]` number cannot be its rank
    in one search. A chunk seen again keeps its first number.
    """

    def __init__(self) -> None:
        self._hits: list[ChunkHit] = []
        self._numbers: dict[str, int] = {}

    def add(self, hits: Sequence[ChunkHit]) -> list[tuple[int, ChunkHit]]:
        """Number a batch of hits; the batch comes back in its own order."""
        numbered: list[tuple[int, ChunkHit]] = []

        for h in hits:
            if h.id not in self._numbers:
                self._hits.append(h)
                self._numbers[h.id] = len(self._hits)
            numbered.append((self._numbers[h.id], h))

        return numbered

    @property
    def hits(self) -> tuple[ChunkHit, ...]:
        """Every chunk seen, so that `hits[n - 1]` is the chunk numbered n."""
        return tuple(self._hits)


SEARCH_TOOL_NAME = "search_notebook"

SEARCH_TOOL: dict[str, Any] = {
    "name": SEARCH_TOOL_NAME,
    "description": (
        "Search the notebook's documents. Returns the most relevant excerpts, each with a "
        "number like [S1], its file and its pages. Call it again with a different query "
        "when the excerpts do not answer the question or the question has several parts."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look for, written as a short standalone question or phrase.",
            }
        },
        "required": ["query"],
    },
}

NO_PASSAGES = "No relevant passages were found in this notebook for that query."
EMPTY_QUERY = "Error: the query is empty. Give the text to search for."


def run_search(
    query: object,
    retrieve: Callable[[str], Sequence[ChunkHit]],
    seen: SeenChunks,
    cutoff: float | None = None,
) -> str:
    """Run one `search_notebook` call and return the text for its tool result.

    `retrieve` gives the hits for a query, best first. When the best one is below the
    cutoff nothing is returned, as in the not-found rule. Otherwise every hit is numbered
    through `seen`, so a chunk found again keeps its number.
    """
    if not isinstance(query, str) or not query.strip():
        return EMPTY_QUERY

    hits = retrieve(query.strip())

    if not hits or hits[0].similarity < (NOT_FOUND_CUTOFF if cutoff is None else cutoff):
        return NO_PASSAGES

    return "\n\n".join(
        f"[S{n}] {h.filename}, {_pages(h)}\n{h.text}" for n, h in seen.add(hits)
    )


def parse_citations(text: str, hits: Sequence[ChunkHit]) -> tuple[Citation, ...]:
    numbers: set[int] = set()

    for group in _MARKER_GROUP.finditer(text):
        for m in _MARKER_NUMBER.finditer(group.group()):
            n = int(m.group(1))
            if 1 <= n <= len(hits):
                numbers.add(n)

    return tuple(
        Citation(
            source_id=hits[n - 1].source_id,
            filename=hits[n - 1].filename,
            page_start=hits[n - 1].page_start,
            page_end=hits[n - 1].page_end,
            number=n,
        )
        for n in sorted(numbers)
    )


_NOT_FOUND_NOISE = " \t\r\n\"'\u201c\u201d\u2018\u2019`*_"


def is_not_found(text: str) -> bool:
    cleaned = text.strip(_NOT_FOUND_NOISE).rstrip(".!")
    cleaned = cleaned.strip(_NOT_FOUND_NOISE)
    return cleaned.casefold() == NOT_FOUND_REPLY


def recent_turns(messages: Sequence[Message], n: int = HISTORY_TURNS) -> list[Turn]:
    """The last `n` question/answer pairs, oldest first, markers stripped."""
    turns: list[Turn] = []

    for first, second in zip(messages, messages[1:]):
        if first.role == "user" and second.role == "assistant":
            turns.append((first.text, strip_markers(second.text)))

    return turns[-n:] if n > 0 else []


def ask_request(
    question: str, turns: Sequence[Turn], system: str = AGENT_SYSTEM
) -> tuple[str, list[dict]]:
    """The first request of an answer: the recent turns, then the question. The model
    finds the excerpts itself with `search_notebook`."""
    messages: list[dict] = []

    for q, a in turns:
        answer = strip_markers(a)
        if not answer:  # the API rejects an empty assistant message
            continue
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": answer})

    messages.append({"role": "user", "content": f"Question: {question}"})
    return system, messages


def _pages(hit: ChunkHit) -> str:
    if hit.page_start == hit.page_end:
        return f"page {hit.page_start}"
    
    return f"pages {hit.page_start}-{hit.page_end}"


def answer_request(
    question: str,
    standalone: str,
    hits: Sequence[ChunkHit],
    turns: Sequence[Turn],
    system: str = ANSWER_SYSTEM,
    tagged: bool = False,
) -> tuple[str, list[dict]]:
    messages: list[dict] = []

    for q, a in turns:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": strip_markers(a)})

    if tagged:
        label = "Passages"
        excerpts = "\n\n".join(
            f"<chunk-S{i}>\n{h.filename}, {_pages(h)}\n{h.text}\n</chunk-S{i}>"
            for i, h in enumerate(hits, start=1)
        )
    else:
        label = "Excerpts"
        excerpts = "\n\n".join(
            f"[S{i}] {h.filename}, {_pages(h)}\n{h.text}" for i, h in enumerate(hits, start=1)
        )

    content = f"{label}:\n\n{excerpts}\n\nQuestion: {question}"

    if standalone != question:
        content += f"\n\nThe same question, standalone: {standalone}"

    messages.append({"role": "user", "content": content})
    return system, messages
