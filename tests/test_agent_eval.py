"""Agentic ask, end to end: does the model search, cite the right page and refuse?

Opt-in and paid: `PAPERBOOKAI_LIVE=1 uv run pytest tests/test_agent_eval.py -s`. It builds a
real notebook in a temporary data folder (embedding every PDF the cases need), then asks each
case through `Paperbook.ask`, so the loop, the tool and the prompt are the app's own. Each
case is asked as the first question of a chat: no history is sent.
PAPERBOOKAI_CASE_SET picks the questions: `hard` (default, `hard_cases.json`), `subset`
(the 12 in `data/prompt_eval/cases.json`) or `all` (the 31 RAG questions). Set
PAPERBOOKAI_SHOW_ANSWERS=1 to print every answer. PAPERBOOKAI_GRADE=1 also has
`claude-opus-5-5` grade each answer (answer_grader.py) against the excerpts the model was
shown, which this test records by watching the retriever; it is off by default. With
PAPERBOOKAI_AGENT_OUT=<folder>, the queries, answer, citations, excerpts seen and grades are
saved to `<folder>/agent.json`. Nothing is asserted about the scores.
"""

import dataclasses
import json
import os
from pathlib import Path

import pytest
from answer_grader import CRITERIA, GradeError, grade_answer
from prompt_scoring import score_citations
from rag_cases import DATA, HARD_CASES_PATH, RagCase, load_rag_cases

from paperbookai.ask import SeenChunks, is_not_found
from paperbookai.config import load_app_config
from paperbookai.core import Paperbook
from paperbookai.errors import PaperbookError
from paperbookai.llm import FuelixLLM
from paperbookai.models import (
    NOT_FOUND_CUTOFF,
    AnswerSources,
    Notebook,
    SearchStarted,
    TextDelta,
)
from paperbookai.storage.vectors import ChunkHit

pytestmark = pytest.mark.live

CASE_SET = os.environ.get("PAPERBOOKAI_CASE_SET", "hard")
_SUBSET = json.loads((DATA / "prompt_eval" / "cases.json").read_text(encoding="utf-8"))
if CASE_SET == "all":
    CASES = load_rag_cases()
elif CASE_SET == "subset":
    CASES = [c for c in load_rag_cases() if c.id in _SUBSET]
else:
    CASES = load_rag_cases(HARD_CASES_PATH)
SHOW = os.environ.get("PAPERBOOKAI_SHOW_ANSWERS") == "1"
GRADE = os.environ.get("PAPERBOOKAI_GRADE") == "1"
OUT = os.environ.get("PAPERBOOKAI_AGENT_OUT")
LOW = 2  # a graded score at or below this is listed as a weak answer


class RecordingRetriever:
    """Wraps the app's retriever and keeps what each search returned, in order."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.calls: list[list[ChunkHit]] = []

    def retrieve(self, notebook: Notebook, query: str, k: int) -> list[ChunkHit]:
        hits = self._inner.retrieve(notebook, query, k)
        self.calls.append(list(hits))
        return hits


def seen_chunks(calls: list[list[ChunkHit]]) -> tuple[ChunkHit, ...]:
    """The chunks the model was shown, numbered as the app numbered them.

    A search whose best hit is under the cutoff shows nothing, so it numbers nothing.
    """
    seen = SeenChunks()
    for hits in calls:
        if hits and hits[0].similarity >= NOT_FOUND_CUTOFF:
            seen.add(hits)
    return seen.hits


def _grade(client, case: RagCase, hits, text: str) -> dict | None:
    try:
        g = grade_answer(client, case, hits, text)
    except (GradeError, PaperbookError) as exc:
        print(f"    grader failed: {exc}")
        return None
    return {"scores": g.scores, "reasons": g.reasons}


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


def test_agent_report(tmp_path, monkeypatch):
    # Every case is asked as the first question of a chat. Otherwise the app would send the
    # earlier cases as history, and the model would refer to them ("my earlier answer").
    monkeypatch.setattr("paperbookai.core.recent_turns", lambda *args, **kwargs: [])
    config = load_app_config()
    config = dataclasses.replace(config, data_dir=tmp_path / "data")
    records: dict[str, dict] = {}
    grader = FuelixLLM(config.fuelix) if GRADE else None

    try:
        with Paperbook.open(config) as book:
            recorder = RecordingRetriever(book._retriever)
            book._retriever = recorder
            nb = book.create_notebook("agent-eval")
            for pdf in sorted({c.pdf for c in CASES if c.pdf}):
                book.add_pdf(nb.id, DATA / "pdfs" / pdf)

            print(f"\n{'id':26} {'ok':>3} {'refused':>7} {'searches':>8} {'cited':>5} "
                  f"{'chars':>5}  g c f r")
            for case in CASES:
                recorder.calls.clear()
                queries: list[str] = []
                pieces: list[str] = []
                citations: tuple = ()
                uncited = False
                error = ""
                try:
                    for event in book.ask(nb.id, case.question):
                        if isinstance(event, SearchStarted):
                            queries.append(event.query)
                        elif isinstance(event, TextDelta):
                            pieces.append(event.text)
                        elif isinstance(event, AnswerSources):
                            citations, uncited = event.citations, event.uncited
                except PaperbookError as exc:
                    error = str(exc)

                text = "".join(pieces).strip()
                seen = seen_chunks(recorder.calls)
                ok = not error and score_citations(case, text, True, citations)
                # The replayed numbering must agree with what the app cited.
                numbering_ok = all(
                    c.number <= len(seen)
                    and (seen[c.number - 1].filename, seen[c.number - 1].page_start,
                         seen[c.number - 1].page_end)
                    == (c.filename, c.page_start, c.page_end)
                    for c in citations
                )
                if not numbering_ok:
                    print("    WARNING: replayed excerpt numbers do not match the citations")
                grade = _grade(grader, case, seen, text) if grader and not error else None
                records[case.id] = {
                    "question": case.question,
                    "queries": queries,
                    "text": text,
                    "citations": [dataclasses.asdict(c) for c in citations],
                    "excerpts_seen": [
                        {"number": n, "filename": h.filename, "page_start": h.page_start,
                         "page_end": h.page_end, "similarity": round(h.similarity, 3)}
                        for n, h in enumerate(seen, start=1)
                    ],
                    "uncited": uncited,
                    "error": error,
                    "correct": ok,
                    "numbering_ok": numbering_ok,
                    "grade": grade,
                }
                marks = " ".join(
                    "-" if grade is None or grade["scores"][c] is None else str(grade["scores"][c])
                    for c in CRITERIA
                )
                print(f"{case.id:26} {'yes' if ok else 'NO':>3} {is_not_found(text)!s:>7} "
                      f"{len(queries):>8} {len(citations):>5} {len(text):>5}  {marks}"
                      + (f"  ERROR {error}" if error else ""))
                for q in queries:
                    print(f"    search: {q}")
                if SHOW:
                    print(f"    {text}\n")
                if grade:
                    for c in CRITERIA:
                        score = grade["scores"][c]
                        if score is not None and score <= LOW:
                            print(f"    {c} {score}: {grade['reasons'][c]}")
    finally:
        if grader:
            grader.close()

    answerable = [c for c in CASES if c.kind == "answerable"]
    out = [c for c in CASES if c.kind != "answerable"]
    print(f"\nAnswerable correct: {sum(records[c.id]['correct'] for c in answerable)}"
          f"/{len(answerable)}; wrong: "
          f"{[c.id for c in answerable if not records[c.id]['correct']] or 'none'}")
    print(f"Out of scope refused: {sum(records[c.id]['correct'] for c in out)}/{len(out)}")
    print(f"Searches per question: {[len(r['queries']) for r in records.values()]}")
    graded = [r["grade"]["scores"] for r in records.values() if r["grade"]]
    if graded:
        means = {c: _mean([g[c] for g in graded if g[c] is not None]) for c in CRITERIA}
        print(f"Graded {len(graded)}/{len(records)}; means: "
              + ", ".join(f"{c} {m:.2f}" for c, m in means.items() if m is not None))

    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / "agent.json").write_text(
            json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
