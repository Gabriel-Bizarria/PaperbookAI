"""Opt-in checks that Haiku and Sonnet follow the ask prompts.

These call Fuel iX for real and cost money. They are skipped unless
PAPERBOOKAI_LIVE=1: `PAPERBOOKAI_LIVE=1 uv run pytest -m live -s`.
"""

import json
from pathlib import Path

import pytest

from paperbookai.ask import (
    answer_request,
    is_not_found,
    parse_citations,
    rewrite_request,
)
from paperbookai.config import load_app_config
from paperbookai.llm import FuelixLLM, text_of
from paperbookai.ingest import chunk_pages, extract_pages, keep_pages
from paperbookai.models import (
    ANSWER_MAX_TOKENS,
    ANSWER_MODEL,
    REWRITE_MAX_TOKENS,
    REWRITE_MODEL,
)
from paperbookai.storage.vectors import ChunkHit

pytestmark = pytest.mark.live

DATA = Path(__file__).parent / "data"
CASES = json.loads((DATA / "prompt_eval" / "ask_live.json").read_text(encoding="utf-8"))
CLEAN_STOPS = {"end_turn", "stop_sequence"}


@pytest.fixture(scope="module")
def client():
    client = FuelixLLM(load_app_config().fuelix)
    yield client
    client.close()


def _hits(case: dict) -> list[ChunkHit]:
    filename = case["pdf"]
    texts = extract_pages((DATA / "pdfs" / filename).read_bytes(), filename)
    wanted = set(case["excerpt_pages"])
    kept, _ = keep_pages(texts, filename)
    chunks = chunk_pages([(n, t) for n, t in kept if n in wanted])
    return [
        ChunkHit(
            id=f"live:{i}",
            text=c.text,
            source_id="live",
            filename=filename,
            page_start=c.page_start,
            page_end=c.page_end,
            similarity=1.0,
        )
        for i, c in enumerate(chunks)
    ]


def _stream_answer(client, case: dict, hits: list[ChunkHit]) -> tuple[str, str | None]:
    question = case["question"]
    system, messages = answer_request(question, question, hits, [])
    with client.messages.stream(model=ANSWER_MODEL, max_tokens=ANSWER_MAX_TOKENS,
                                system=system, messages=messages) as stream:
        text = "".join(stream.text_stream)
        return text, stream.get_final_message().stop_reason


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_live_ask_prompt(client, case):
    kind = case["kind"]
    if kind == "rewrite":
        turns = [tuple(t) for t in case["turns"]]
        system, messages = rewrite_request(case["question"], turns)
        result = client.messages.create(model=REWRITE_MODEL, max_tokens=REWRITE_MAX_TOKENS,
                                        system=system, messages=messages)
        text = text_of(result)
        print(f"\n[{case['id']}] {text}")
        assert result.stop_reason in CLEAN_STOPS
        for term in case["expect_terms"]:
            assert term.casefold() in text.casefold()
        return

    hits = _hits(case)
    assert hits, "no excerpts built"
    text, stop = _stream_answer(client, case, hits)
    print(f"\n[{case['id']}] {text}")
    assert stop in CLEAN_STOPS
    if kind == "answer":
        citations = parse_citations(text, hits)
        assert citations
        page = case["expect_cited_page"]
        assert any(c.page_start <= page <= c.page_end for c in citations)
    elif kind == "not_found":
        assert is_not_found(text)
    else:
        pytest.fail(f"unknown case kind {kind!r}")
