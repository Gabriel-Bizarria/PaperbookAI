import json

import pytest
from prompt_candidates import PROMPTS_PATH, load_prompt

from paperbookai.models import ANSWER_SYSTEM


def test_current_is_the_apps_prompt():
    assert load_prompt("current") == (ANSWER_SYSTEM, False)


def test_extends_appends_to_the_base(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"x": {"extends": "current", "append": "\nMore.", "excerpts": "plain"}}))
    assert load_prompt("x", path) == (ANSWER_SYSTEM + "\nMore.", False)


def test_bad_excerpt_format_is_rejected(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"x": {"system": "s", "excerpts": "xml"}}))
    with pytest.raises(ValueError):
        load_prompt("x", path)


def test_shipped_candidates_load_and_keep_the_refusal_phrase():
    names = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    assert set(names) == {"tagged", "tagged_examples"}
    for name in names:
        system, _ = load_prompt(name)
        assert "not found in this notebook" in system
    assert load_prompt("tagged")[1] and load_prompt("tagged_examples")[1]
    assert "<chunk-S1>" in load_prompt("tagged_examples")[0]


def test_prompt_eval_subset_names_real_questions():
    from rag_cases import DATA, load_rag_cases

    subset = json.loads((DATA / "prompt_eval" / "cases.json").read_text(encoding="utf-8"))
    known = {c.id: c for c in load_rag_cases()}
    assert len(subset) == len(set(subset)) == 12
    assert set(subset) <= set(known)
    assert {known[i].kind for i in subset} == {"answerable", "out_of_scope"}


def test_hard_cases_are_valid_and_do_not_reuse_rag_ids():
    from rag_cases import HARD_CASES_PATH, load_rag_cases

    hard = load_rag_cases(HARD_CASES_PATH)
    assert len(hard) == 10
    assert not {c.id for c in hard} & {c.id for c in load_rag_cases()}
