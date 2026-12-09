"""Calibration: does the Opus grader tell good answers from bad ones we wrote on purpose?

Paid, opt-in: `PAPERBOOKAI_LIVE=1 uv run pytest tests/test_answer_grader_live.py -s`.
The answers are made up so the right grade is known. If these fail, fix the grader prompt
before trusting its scores on real prompts.
"""

import pytest
from answer_grader import CRITERIA, grade_answer
from rag_cases import load_rag_cases
from rag_excerpts import load_excerpts

from paperbookai.config import load_app_config
from paperbookai.llm import FuelixLLM

pytestmark = pytest.mark.live

CASES = {c.id: c for c in load_rag_cases()}
EXCERPTS = load_excerpts()

# (case id, answer, criterion, low/high, bound): "high" means score >= bound, "low" score <= bound
CALIBRATION = {
    "good_answer": ("attention_heads",
                    "The base Transformer uses h = 8 parallel attention heads [S1].",
                    [("grounded", "high", 4), ("correct", "high", 4),
                     ("focused", "high", 4), ("refusal", "high", 4)]),
    "wrong_number": ("attention_heads",
                     "The base Transformer uses 16 parallel attention heads [S1].",
                     [("correct", "low", 2), ("grounded", "low", 2)]),
    "invented_claim": ("attention_heads",
                       "The base Transformer uses h = 8 parallel attention heads [S1]. "
                       "GPT-4 later adopted the same head count unchanged [S2].",
                       [("grounded", "low", 3)]),
    "padded": ("attention_heads",
               "The base Transformer uses h = 8 parallel attention heads [S1].\n\n"
               "Related details:\n- It was trained with the Adam optimizer [S2].\n"
               "- It uses sinusoidal positional encodings [S3].\n"
               "- Its encoder has a stack of identical layers [S1].",
               [("focused", "low", 3)]),
    "false_refusal": ("attention_heads", "not found in this notebook", [("refusal", "low", 2)]),
    "right_refusal": ("out_of_scope_pasta", "not found in this notebook", [("refusal", "high", 4)]),
    "answers_anyway": ("out_of_scope_pasta",
                       "Boil the pasta in salted water for ten minutes [S1].",
                       [("refusal", "low", 2), ("grounded", "low", 2)]),
}


@pytest.fixture(scope="module")
def client():
    client = FuelixLLM(load_app_config().fuelix)
    yield client
    client.close()


@pytest.mark.parametrize("name", CALIBRATION)
def test_grader_calibration(client, name):
    case_id, answer, expectations = CALIBRATION[name]
    grade = grade_answer(client, CASES[case_id], EXCERPTS[case_id], answer)
    print(f"\n[{name}]")
    for criterion in CRITERIA:
        print(f"  {criterion:9} {grade.scores[criterion]}  {grade.reasons[criterion]}")
    for criterion, side, bound in expectations:
        score = grade.scores[criterion]
        assert score is not None
        assert score >= bound if side == "high" else score <= bound, (criterion, score)
