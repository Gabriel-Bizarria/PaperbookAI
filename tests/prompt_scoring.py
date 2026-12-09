"""Scores one generated answer against its RAG question.

An answerable question is right when the answer is not a refusal and cites a chunk
from the expected PDF that covers an expected page. An out-of-scope question is right
when the answer is the not-found reply. `expected_in_excerpts` says whether the saved
excerpts contained the expected page at all, since no prompt can cite what it was not given.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from rag_cases import RagCase

from paperbookai.ask import is_not_found, parse_citations
from paperbookai.models import Citation
from paperbookai.storage.vectors import ChunkHit

CLEAN_STOPS = {"end_turn", "stop_sequence"}


@dataclass(frozen=True)
class Score:
    refused: bool
    cited_expected: bool
    uncited: bool
    clean_stop: bool
    expected_in_excerpts: bool
    correct: bool


def _covers(filename: str, start: int, end: int, case: RagCase) -> bool:
    return filename == case.pdf and any(start <= p <= end for p in case.pages)


def score_citations(
    case: RagCase, text: str, clean_stop: bool, citations: Sequence[Citation]
) -> bool:
    """Whether an answer from the app is right, judged by the citations it saved.

    Same rule as `score_answer`, for runs where the model found its own excerpts, so
    there is no fixed list of hits to look the markers up in.
    """
    refused = is_not_found(text)

    if case.kind == "answerable":
        cited = any(_covers(c.filename, c.page_start, c.page_end, case) for c in citations)
        return clean_stop and not refused and cited

    return clean_stop and refused


def score_answer(case: RagCase, text: str, stop: str | None, hits: list[ChunkHit]) -> Score:
    refused = is_not_found(text)
    citations = parse_citations(text, hits)

    cited = any(_covers(c.filename, c.page_start, c.page_end, case) for c in citations)

    in_excerpts = any(_covers(h.filename, h.page_start, h.page_end, case) for h in hits)

    clean = stop in CLEAN_STOPS
    
    if case.kind == "answerable":
        correct = clean and not refused and cited
    else:
        correct = clean and refused
    return Score(refused, cited, not refused and not citations, clean, in_excerpts, correct)
