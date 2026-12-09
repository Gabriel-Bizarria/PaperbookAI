"""Questions for the RAG evaluation, read from `data/rag_eval/questions.json`.

An `answerable` case names the PDF and the page(s) where the answer lives: a
retrieval counts as a hit when one of the top chunks comes from that PDF and
covers one of those pages. An `out_of_scope` case has no answer in any document;
it is used to see how high the similarity of a weak match gets.
"""

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).parent / "data"
HARD_CASES_PATH = DATA / "prompt_eval" / "hard_cases.json"
KINDS = {"answerable", "out_of_scope"}


@dataclass(frozen=True)
class RagCase:
    id: str
    kind: str
    question: str
    pdf: str | None = None
    pages: tuple[int, ...] = ()


def load_rag_cases(path: Path = DATA / "rag_eval" / "questions.json") -> list[RagCase]:
    cases = [_parse(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("RAG case ids must be unique")
    return cases


def _parse(raw: dict) -> RagCase:
    case = RagCase(
        id=raw["id"],
        kind=raw["kind"],
        question=raw["question"],
        pdf=raw.get("pdf"),
        pages=tuple(raw.get("pages", ())),
    )
    if case.kind not in KINDS:
        raise ValueError(f"{case.id}: unknown kind {case.kind!r}")
    if case.kind == "answerable":
        if not case.pdf or not case.pages:
            raise ValueError(f"{case.id}: an answerable case needs a pdf and pages")
        if not (DATA / "pdfs" / case.pdf).is_file():
            raise ValueError(f"{case.id}: {case.pdf} is not in tests/data/pdfs")
        if min(case.pages) < 1:
            raise ValueError(f"{case.id}: pages count from 1")
    elif case.pdf or case.pages:
        raise ValueError(f"{case.id}: an out_of_scope case has no pdf or pages")
    return case
