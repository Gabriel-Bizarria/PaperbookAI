import json

import pytest

from rag_cases import RagCase, load_rag_cases


def test_the_shipped_cases_load():
    cases = load_rag_cases()
    assert cases
    assert {c.kind for c in cases} <= {"answerable", "out_of_scope"}


def test_an_answerable_case_keeps_its_pdf_and_pages():
    case = next(c for c in load_rag_cases() if c.id == "attention_heads")
    assert case == RagCase(
        id="attention_heads",
        kind="answerable",
        question="How many parallel attention heads does the base Transformer use?",
        pdf="attention_is_all_you_need_article.pdf",
        pages=(5,),
    )


@pytest.mark.parametrize(
    "raw",
    [
        {"id": "a", "kind": "maybe", "question": "?"},
        {"id": "a", "kind": "answerable", "question": "?"},
        {"id": "a", "kind": "answerable", "question": "?", "pdf": "missing.pdf", "pages": [1]},
        {"id": "a", "kind": "answerable", "question": "?",
         "pdf": "attention_is_all_you_need_article.pdf", "pages": [0]},
        {"id": "a", "kind": "out_of_scope", "question": "?", "pdf": "x.pdf"},
    ],
)
def test_a_malformed_case_is_rejected(tmp_path, raw):
    path = tmp_path / "q.json"
    path.write_text(json.dumps([raw]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rag_cases(path)


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "q.json"
    case = {"id": "a", "kind": "out_of_scope", "question": "?"}
    path.write_text(json.dumps([case, case]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_rag_cases(path)
