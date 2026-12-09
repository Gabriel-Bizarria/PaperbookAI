import re
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Any, Protocol
from paperbookai.models import HISTORY_TURNS, NOT_FOUND_REPLY, Citation, Message
from paperbookai.storage.vectors import ChunkHit

"""Ask flow, pure parts: prompt builders and the citation-marker reader."""

Turn = tuple[str, str]  # a question and its answer

# One marker group: [S2], [s2], [S1, S3]. Adjacent groups ([S1][S3]) match separately.
_MARKER_GROUP = re.compile(r"\[\s*S\s*\d+(?:\s*,\s*S\s*\d+)*\s*\]", re.IGNORECASE)
_MARKER_WITH_BLANKS = re.compile(r"[ \t]*" + _MARKER_GROUP.pattern, re.IGNORECASE)
_MARKER_NUMBER = re.compile(r"S\s*(\d+)", re.IGNORECASE)

REWRITE_SYSTEM = (
    "Rewrite the user's latest question into one that stands on its own. "
    "Use the earlier conversation only to resolve references such as pronouns "
    "and phrases like 'the second paper'. Keep the question's language. "
    "Output only the standalone question, with no preface or explanation."
)


#TODO: Evaluate this prompt and check if we can improve the output of the model.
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
- Otherwise answer in the language of the question."""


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


def rewrite_request(question: str, turns: Sequence[Turn]) -> tuple[str, list[dict]]:
    history = "\n\n".join(f"Question: {q}\nAnswer: {strip_markers(a)}" for q, a in turns)

    content = (
        f"<conversation>\n{history}\n</conversation>\n\n"
        f"<latest_question>\n{question}\n</latest_question>"
    )
    return REWRITE_SYSTEM, [{"role": "user", "content": content}]


def _pages(hit: ChunkHit) -> str:
    if hit.page_start == hit.page_end:
        return f"page {hit.page_start}"
    
    return f"pages {hit.page_start}-{hit.page_end}"


def answer_request(
    question: str,
    standalone: str,
    hits: Sequence[ChunkHit],
    turns: Sequence[Turn],
) -> tuple[str, list[dict]]:
    messages: list[dict] = []

    for q, a in turns:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": strip_markers(a)})

    excerpts = "\n\n".join(
        f"[S{i}] {h.filename}, {_pages(h)}\n{h.text}" for i, h in enumerate(hits, start=1)
    )

    content = f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"

    if standalone != question:
        content += f"\n\nThe same question, standalone: {standalone}"

    messages.append({"role": "user", "content": content})
    return ANSWER_SYSTEM, messages
