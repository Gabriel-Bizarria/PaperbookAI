import json

import pytest
from answer_grader import GradeError, grade_answer, grader_request, parse_grade
from rag_cases import RagCase

from paperbookai.storage.vectors import ChunkHit

HITS = [ChunkHit("1", "Eight heads.", "s", "a.pdf", 5, 5, 0.9)]
CASE = RagCase("q", "answerable", "How many heads?", "a.pdf", (5,))
OUT = RagCase("o", "out_of_scope", "How to cook pasta?")


def reply(**overrides):
    entry = {"score": 5, "reason": "ok"}
    body = {name: entry for name in ("grounded", "correct", "focused", "refusal")}
    body.update(overrides)
    return json.dumps(body)


def test_parse_scores_and_reasons():
    g = parse_grade(reply(correct={"score": 2, "reason": "wrong number"}))
    assert g.scores == {"grounded": 5, "correct": 2, "focused": 5, "refusal": 5}
    assert g.reasons["correct"] == "wrong number"


def test_parse_finds_json_inside_text_and_allows_null():
    text = "Here you go:\n```json\n" + reply(grounded={"score": None, "reason": "n/a"}) + "\n```"
    assert parse_grade(text).scores["grounded"] is None


@pytest.mark.parametrize("bad", [
    "no json here",
    "{not json}",
    reply(correct={"score": 6, "reason": "x"}),
    reply(correct={"score": True, "reason": "x"}),
    reply(refusal={"score": None, "reason": "x"}),
    json.dumps({"grounded": {"score": 5}}),
])
def test_parse_rejects_bad_replies(bad):
    with pytest.raises(GradeError):
        parse_grade(bad)


def test_request_holds_question_excerpts_answer_and_location():
    _, messages = grader_request(CASE, HITS, "Eight [S1].")
    content = messages[0]["content"]
    assert "[S1] a.pdf, pages 5-5\nEight heads." in content
    assert "How many heads?" in content and "Eight [S1]." in content
    assert "a.pdf, page(s) 5" in content
    assert "No document in the notebook" in grader_request(OUT, HITS, "x")[1][0]["content"]


class _Block:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Client:
    def __init__(self, text):
        self.text, self.calls = text, []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return type("R", (), {"content": [_Block(self.text)]})()


def test_grade_answer_uses_the_grader_model():
    client = _Client(reply())
    g = grade_answer(client, CASE, HITS, "Eight [S1].")
    assert g.scores["refusal"] == 5
    assert client.calls[0]["model"] == "claude-opus-5-5"
    assert client.calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}
