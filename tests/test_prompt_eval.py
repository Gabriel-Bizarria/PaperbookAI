"""Prompt evaluation: which answer prompt makes Sonnet cite, stay grounded and refuse?

Opt-in and paid (one Sonnet call per question and prompt):
`PAPERBOOKAI_LIVE=1 uv run pytest tests/test_prompt_eval.py -s`.
Every prompt gets the same saved excerpts (see rag_excerpts.py), so only the prompt changes.
`PAPERBOOKAI_PROMPTS` is a comma list of names (default `current`, the app's ANSWER_SYSTEM);
other names come from `data/prompt_eval/answer_prompts.json` (see prompt_candidates.py). Set PAPERBOOKAI_SHOW_ANSWERS=1
to print every answer. Each answer is also graded by `claude-opus-5-5` (answer_grader.py) on
grounded, correct, focused and refusal; PAPERBOOKAI_GRADE=0 turns that off. With
PAPERBOOKAI_PROMPT_OUT=<folder>, answers and grades are saved there as `<prompt>.json`, and
PAPERBOOKAI_REUSE_ANSWERS=1 reuses the saved answers, so a regrade costs no Sonnet calls.
PAPERBOOKAI_CASE_SET picks the questions: `subset` (default, the 12 in
`data/prompt_eval/cases.json`), `all` (the 31 RAG questions) or `hard` (`hard_cases.json`). Nothing is asserted about the scores until a baseline run sets thresholds.
Out-of-scope questions are sent to Sonnet here even though the app's cutoff would skip them.
"""

import json
import os
from pathlib import Path

import pytest
from answer_grader import CRITERIA, GradeError, grade_answer
from prompt_candidates import load_prompt
from prompt_scoring import Score, score_answer
from rag_cases import DATA, HARD_CASES_PATH, load_rag_cases
from rag_excerpts import load_excerpts

from paperbookai.ask import answer_request
from paperbookai.config import load_app_config
from paperbookai.errors import PaperbookError
from paperbookai.llm import FuelixLLM, text_of
from paperbookai.models import ANSWER_MAX_TOKENS, ANSWER_MODEL

pytestmark = pytest.mark.live

CASE_SET = os.environ.get("PAPERBOOKAI_CASE_SET", "subset")
_SUBSET = json.loads((DATA / "prompt_eval" / "cases.json").read_text(encoding="utf-8"))
if CASE_SET == "hard":
    CASES = load_rag_cases(HARD_CASES_PATH)
elif CASE_SET == "all":
    CASES = load_rag_cases()
else:
    CASES = [c for c in load_rag_cases() if c.id in _SUBSET]
EXCERPTS = load_excerpts()
NAMES = os.environ.get("PAPERBOOKAI_PROMPTS", "current").split(",")
SHOW = os.environ.get("PAPERBOOKAI_SHOW_ANSWERS") == "1"
GRADE = os.environ.get("PAPERBOOKAI_GRADE", "1") != "0"
OUT = os.environ.get("PAPERBOOKAI_PROMPT_OUT")
REUSE = os.environ.get("PAPERBOOKAI_REUSE_ANSWERS") == "1"
LOW = 2  # a graded score at or below this is listed as a weak answer
RESULTS: dict[str, dict] = {}


@pytest.fixture(scope="module")
def client():
    client = FuelixLLM(load_app_config().fuelix)
    yield client
    client.close()


def _saved(name: str) -> dict:
    path = Path(OUT) / f"{name}.json" if OUT else None
    if REUSE and path and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _grades(client, case, hits, text) -> dict | None:
    if not GRADE:
        return None
    try:
        g = grade_answer(client, case, hits, text)
    except (GradeError, PaperbookError) as exc:
        print(f"    grader failed: {exc}")
        return None
    return {"scores": g.scores, "reasons": g.reasons}


def _mean(values: list[int]) -> float | None:
    return sum(values) / len(values) if values else None


@pytest.mark.parametrize("name", NAMES)
def test_prompt_report(client, name):
    system, tagged = load_prompt(name)
    saved = _saved(name)
    records: dict[str, dict] = {}
    scores: list[tuple[str, Score | None]] = []
    print(f"\n=== prompt {name} ===")
    print(f"{'id':26} {'ok':>3} {'refused':>7} {'cited':>5} {'uncited':>7} {'in excerpts':>11} "
          f"{'chars':>5}  g c f r")
    for case in CASES:
        hits = EXCERPTS[case.id]
        if case.id in saved:
            text, stop = saved[case.id]["text"], saved[case.id]["stop"]
        else:
            _, messages = answer_request(
                case.question, case.question, hits, [], system=system, tagged=tagged
            )
            try:
                reply = client.messages.create(
                    model=ANSWER_MODEL, max_tokens=ANSWER_MAX_TOKENS, system=system,
                    messages=messages,
                )
            except PaperbookError as exc:
                print(f"{case.id:26} ERROR {exc}")
                scores.append((case.id, None))
                continue
            text, stop = text_of(reply), reply.stop_reason
        s = score_answer(case, text, stop, hits)
        scores.append((case.id, s))
        grade = _grades(client, case, hits, text)
        records[case.id] = {"text": text, "stop": stop, "grade": grade}
        marks = " ".join(
            "-" if grade is None or grade["scores"][c] is None else str(grade["scores"][c])
            for c in CRITERIA
        )
        print(f"{case.id:26} {'yes' if s.correct else 'NO':>3} {s.refused!s:>7} "
              f"{s.cited_expected!s:>5} {s.uncited!s:>7} {s.expected_in_excerpts!s:>11} "
              f"{len(text):>5}  {marks}")
        if SHOW:
            print(f"    {text}\n")
        if grade:
            for c in CRITERIA:
                score = grade["scores"][c]
                if score is not None and score <= LOW:
                    print(f"    {c} {score}: {grade['reasons'][c]}")
    if OUT:
        Path(OUT).mkdir(parents=True, exist_ok=True)
        (Path(OUT) / f"{name}.json").write_text(
            json.dumps(records, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    kinds = {c.id: c.kind for c in CASES}
    done = [(i, s) for i, s in scores if s]
    answerable = [(i, s) for i, s in done if kinds[i] == "answerable"]
    out = [(i, s) for i, s in done if kinds[i] != "answerable"]
    reachable = [(i, s) for i, s in answerable if s.expected_in_excerpts]
    graded = [r["grade"]["scores"] for r in records.values() if r["grade"]]
    RESULTS[name] = {
        "right": sum(s.correct for _, s in reachable), "reachable": len(reachable),
        "refused_wrongly": [i for i, s in answerable if s.refused],
        "uncited": [i for i, s in answerable if s.uncited],
        "out_right": sum(s.correct for _, s in out), "out": len(out),
        "unclean": [i for i, s in done if not s.clean_stop],
        "wrong": [i for i, s in reachable if not s.correct],
        "errors": [i for i, s in scores if s is None],
        "means": {c: _mean([g[c] for g in graded if g[c] is not None]) for c in CRITERIA},
        "graded": len(graded),
        "weak": [i for i, r in records.items() if r["grade"] and any(
            v is not None and v <= LOW for v in r["grade"]["scores"].values())],
    }
    r = RESULTS[name]
    print(f"\nCorrect among answerable with the page in the excerpts: "
          f"{r['right']}/{r['reachable']}; wrong: {r['wrong'] or 'none'}")
    print(f"Out of scope refused: {r['out_right']}/{r['out']}")
    if GRADE:
        print(f"Graded {r['graded']}/{len(records)}; means: "
              + ", ".join(f"{c} {m:.2f}" for c, m in r["means"].items() if m is not None)
              + f"; weak answers: {r['weak'] or 'none'}")


def test_prompt_comparison():
    if len(RESULTS) < 2:
        pytest.skip("needs two or more prompts")
    print(f"\n{'prompt':>14} {'answerable':>10} {'out of scope':>12} "
          f"{'grounded':>8} {'correct':>7} {'focused':>7} {'refusal':>7}  weak answers")
    for name, r in RESULTS.items():
        means = [f"{r['means'][c]:{w}.2f}" if r["means"][c] is not None else f"{'-':>{w}}"
                 for c, w in zip(CRITERIA, (8, 7, 7, 7), strict=True)]
        print(f"{name:>14} {r['right']:>5}/{r['reachable']:<4} {r['out_right']:>7}/{r['out']:<4} "
              f"{' '.join(means)}  {r['weak'] or '-'}")
    print("\nFalse refusals / uncited / cut off / errors:")
    for name, r in RESULTS.items():
        print(f"{name:>14} {r['refused_wrongly'] or '-'} / {r['uncited'] or '-'} / "
              f"{r['unclean'] or '-'} / {r['errors'] or '-'}")
