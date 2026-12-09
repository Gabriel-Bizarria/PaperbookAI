"""Model grader for answers: a separate `claude-opus-5-5` call that never sees the answer prompt.

It gets the question, the numbered excerpts the answer was written from, and the answer, and
scores four criteria from 1 to 5, each with a one-line reason: `grounded`, `correct`, `focused`
and `refusal`. The first three are `None` when the answer is a refusal, since nothing is claimed.
Refusals are judged against the excerpts, not the whole PDF: a refusal is right when the
excerpts do not contain the answer, even if the PDF does.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_cases import RagCase

from paperbookai.llm import text_of
from paperbookai.storage.vectors import ChunkHit

GRADER_MODEL = "claude-opus-5-5"
GRADER_MAX_TOKENS = 1000
CRITERIA = ("grounded", "correct", "focused", "refusal")

GRADER_SYSTEM = """\
You grade one answer from a question-answering tool that may use only numbered excerpts \
from documents. You get the question, the excerpts, the answer, and a note on where the \
answer should be found. Judge only what is in front of you.

The tool must cite each claim with markers such as [S2] that point to an excerpt, and must \
reply exactly "not found in this notebook" when the excerpts do not contain the answer.

Score each criterion from 1 (very bad) to 5 (excellent):
- grounded: every claim is supported by the excerpt it cites. Facts from outside the \
excerpts, invented details and citations that point to an excerpt that does not say it lower \
the score.
- correct: the answer responds to the question and its facts match the excerpts.
- focused: it answers what was asked. Extra sections, unrelated material and padding lower \
the score.
- refusal: the answer refuses exactly when the excerpts lack the answer. Give 5 when it \
refuses and the excerpts really do not contain the answer, or answers and they do. Give 1 \
when it refuses although the excerpts contain the answer, or answers although they do not.

If the answer is a refusal, grounded, correct and focused do not apply: use null for them.

Reply with only a JSON object of this shape, with no other text:
{"grounded": {"score": 5, "reason": "..."}, "correct": {"score": 5, "reason": "..."}, \
"focused": {"score": 5, "reason": "..."}, "refusal": {"score": 5, "reason": "..."}}
Each reason is one short sentence."""


class GradeError(ValueError):
    """The grader's reply could not be read as the four scores."""


@dataclass(frozen=True)
class Grade:
    scores: dict[str, int | None]
    reasons: dict[str, str]


def _location(case: RagCase) -> str:
    if case.kind == "answerable":
        pages = ", ".join(str(p) for p in case.pages)
        return f"The answer to this question is in {case.pdf}, page(s) {pages}."
    return "No document in the notebook answers this question."


def grader_request(case: RagCase, hits: Sequence[ChunkHit], answer: str) -> tuple[str, list[dict]]:
    excerpts = "\n\n".join(
        f"[S{i}] {h.filename}, pages {h.page_start}-{h.page_end}\n{h.text}"
        for i, h in enumerate(hits, start=1)
    )
    content = (
        f"<excerpts>\n{excerpts}\n</excerpts>\n\n"
        f"<question>\n{case.question}\n</question>\n\n"
        f"<note>\n{_location(case)}\n</note>\n\n"
        f"<answer>\n{answer}\n</answer>"
    )
    return GRADER_SYSTEM, [{"role": "user", "content": content}]


def parse_grade(text: str) -> Grade:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise GradeError(f"no JSON in the grader's reply: {text[:80]!r}")
    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise GradeError(f"grader's JSON does not parse: {exc}") from exc
    scores: dict[str, int | None] = {}
    reasons: dict[str, str] = {}
    for name in CRITERIA:
        entry = raw.get(name) if isinstance(raw, dict) else None
        if not isinstance(entry, dict) or "score" not in entry:
            raise GradeError(f"missing criterion {name!r}")
        score = entry["score"]
        if score is not None and (isinstance(score, bool) or score not in range(1, 6)):
            raise GradeError(f"{name} score must be 1 to 5 or null, got {score!r}")
        scores[name] = score
        reasons[name] = str(entry.get("reason", ""))
    if scores["refusal"] is None:
        raise GradeError("refusal is always scored")
    return Grade(scores, reasons)


def grade_answer(client, case: RagCase, hits: Sequence[ChunkHit], answer: str) -> Grade:
    system, messages = grader_request(case, hits, answer)
    # Fuel iX refuses claude-opus-5-5 on prompts of 1024 tokens or more without a cache breakpoint.
    cached_system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    reply = client.messages.create(
        model=GRADER_MODEL, max_tokens=GRADER_MAX_TOKENS, system=cached_system, messages=messages
    )
    return parse_grade(text_of(reply))
