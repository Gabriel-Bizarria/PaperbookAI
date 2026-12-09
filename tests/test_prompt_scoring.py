from prompt_scoring import score_answer
from rag_cases import RagCase

from paperbookai.storage.vectors import ChunkHit


def hit(n, filename, start, end):
    return ChunkHit(f"{n}", "t", "s", filename, start, end, 0.5)


HITS = [hit(1, "a.pdf", 4, 5), hit(2, "b.pdf", 5, 5)]
ANSWERABLE = RagCase("q", "answerable", "?", "a.pdf", (5,))
OUT = RagCase("o", "out_of_scope", "?")


def test_cited_expected_page_is_correct():
    s = score_answer(ANSWERABLE, "Eight heads [S1].", "end_turn", HITS)
    assert s.cited_expected and s.correct and not s.uncited and s.expected_in_excerpts


def test_citing_the_wrong_file_is_not_correct():
    s = score_answer(ANSWERABLE, "Eight heads [S2].", "end_turn", HITS)
    assert not s.cited_expected and not s.correct and not s.uncited


def test_refusing_an_answerable_question_is_not_correct():
    s = score_answer(ANSWERABLE, "not found in this notebook", "end_turn", HITS)
    assert s.refused and not s.correct and not s.uncited


def test_answer_without_markers_is_uncited():
    s = score_answer(ANSWERABLE, "Eight heads.", "end_turn", HITS)
    assert s.uncited and not s.correct


def test_cut_off_answer_is_not_correct():
    assert not score_answer(ANSWERABLE, "Eight [S1].", "max_tokens", HITS).correct


def test_out_of_scope_needs_the_refusal():
    assert score_answer(OUT, "Not found in this notebook.", "end_turn", HITS).correct
    assert not score_answer(OUT, "Pasta is boiled [S1].", "end_turn", HITS).correct


def test_expected_page_missing_from_excerpts():
    case = RagCase("q", "answerable", "?", "a.pdf", (25,))
    assert not score_answer(case, "x [S1]", "end_turn", HITS).expected_in_excerpts
