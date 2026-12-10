from paperbookai.ask import (
    NO_PASSAGES,
    SEARCH_TOOL_NAME,
    SeenChunks,
    answer_request,
    ask_request,
    is_not_found,
    parse_citations,
    recent_turns,
    run_search,
    strip_markers,
)
from paperbookai.models import (
    AGENT_SYSTEM,
    ANSWER_SYSTEM,
    MAX_SEARCHES,
    NOT_FOUND_REPLY,
    Message,
)
from paperbookai.storage.vectors import ChunkHit


def hit(n, filename="a.pdf", start=1, end=1):
    return ChunkHit(
        id=f"s{n}:0",
        text=f"chunk text {n}",
        source_id=f"s{n}",
        filename=filename,
        page_start=start,
        page_end=end,
        similarity=0.9 - n / 100,
    )


HITS = [hit(n, filename=f"f{n}.pdf", start=n, end=n) for n in range(1, 6)]


def msg(role, text, i=0):
    return Message(f"m{i}", "nb", role, text, None, None, "2026-12-07T00:00:00")


def test_seen_chunks_numbers_a_batch_in_order():
    seen = SeenChunks()
    assert seen.add(HITS[:3]) == [(1, HITS[0]), (2, HITS[1]), (3, HITS[2])]
    assert seen.hits == tuple(HITS[:3])


def test_seen_chunks_continues_numbering_and_keeps_first_number():
    seen = SeenChunks()
    seen.add(HITS[:2])
    second = seen.add([HITS[1], HITS[3], HITS[0]])

    assert second == [(2, HITS[1]), (3, HITS[3]), (1, HITS[0])]
    assert seen.hits == (HITS[0], HITS[1], HITS[3])


def test_citations_resolve_numbers_from_a_later_search():
    seen = SeenChunks()
    seen.add(HITS[:2])
    seen.add(HITS[3:5])

    cites = parse_citations("a [S1] b [S4]", seen.hits)
    assert [(c.number, c.filename) for c in cites] == [(1, "f1.pdf"), (4, "f5.pdf")]


def test_parse_single_and_repeated():
    cites = parse_citations("x [S2] y [S2]", HITS)
    assert len(cites) == 1
    c = cites[0]
    assert (c.number, c.source_id, c.filename, c.page_start, c.page_end) == (2, "s2", "f2.pdf", 2, 2)


def test_parse_grouped_forms():
    for text in ("[S1][S3]", "[S1, S3]", "[s3 , s1]"):
        assert tuple(c.number for c in parse_citations(text, HITS)) == (1, 3)


def test_parse_ignores_out_of_range_and_plain_refs():
    assert parse_citations("see [12] and [S9]", HITS) == ()


def test_parse_no_markers():
    assert parse_citations("plain text", HITS) == ()


def test_strip_markers():
    assert strip_markers("A [S1] b [S2, S3]. [12]") == "A b. [12]"


def test_strip_markers_out_of_range():
    assert strip_markers("A [S9] b") == "A b"


def test_is_not_found_variants():
    assert is_not_found("not found in this notebook")
    assert is_not_found(" Not found in this notebook. ")
    assert is_not_found("NOT FOUND IN THIS NOTEBOOK!")
    assert is_not_found('"not found in this notebook"')
    assert is_not_found("**Not found in this notebook.**")
    assert not is_not_found("The method is not found in this notebook's first paper, but...")


def test_recent_turns_last_three_pairs():
    ms = []
    for i in range(4):
        ms.append(msg("user", f"q{i}", 2 * i))
        ms.append(msg("assistant", f"a{i} [S1]", 2 * i + 1))
    assert recent_turns(ms) == [("q1", "a1"), ("q2", "a2"), ("q3", "a3")]


def test_recent_turns_drops_leading_assistant():
    ms = [msg("assistant", "orphan"), msg("user", "q"), msg("assistant", "a")]
    assert recent_turns(ms) == [("q", "a")]


def test_answer_request_numbers_excerpts():
    hits = [hit(1, "one.pdf", 1, 1), hit(2, "two.pdf", 3, 4)]
    system, messages = answer_request("q?", "q?", hits, [])
    final = messages[-1]["content"]
    assert final.index("[S1]") < final.index("[S2]")
    assert "one.pdf" in final and "two.pdf" in final
    assert "3-4" in final
    assert "chunk text 1" in final and "chunk text 2" in final
    assert "not found in this notebook" in system
    assert "[S" in system


def test_answer_request_standalone_only_when_rewritten():
    _, same = answer_request("What is X?", "What is X?", HITS, [])
    assert same[-1]["content"].count("What is X?") == 1
    _, diff = answer_request("And Y?", "What is Y in paper Z?", HITS, [])
    assert "And Y?" in diff[-1]["content"]
    assert "What is Y in paper Z?" in diff[-1]["content"]


def test_answer_request_turns_are_stripped():
    turns = [("q0", "answer [S1]")]
    system, messages = answer_request("q1", "q1", HITS, turns)
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == "answer"
    assert "[S" not in messages[0]["content"] + messages[1]["content"]


def test_system_prompt_defaults_and_can_be_replaced():
    assert answer_request("q", "q", HITS, [])[0] == ANSWER_SYSTEM
    assert answer_request("q", "q", HITS, [], system="custom")[0] == "custom"


def test_ask_request_uses_the_agent_prompt_and_the_turns():
    system, messages = ask_request("How many?", [("What is it?", "A model [S1].")])
    assert system == AGENT_SYSTEM
    assert messages == [
        {"role": "user", "content": "What is it?"},
        {"role": "assistant", "content": "A model."},
        {"role": "user", "content": "Question: How many?"},
    ]
    assert ask_request("q", [], system="custom")[0] == "custom"


def test_ask_request_skips_turns_whose_answer_is_only_markers():
    # The API rejects an empty assistant message, so the whole turn is left out.
    turns = [("lost?", "[S1]"), ("What is it?", "A model [S1].")]
    _system, messages = ask_request("How many?", turns)
    assert [m["content"] for m in messages] == [
        "What is it?", "A model.", "Question: How many?"
    ]


def test_agent_prompt_names_the_tool_the_limit_and_the_not_found_reply():
    assert SEARCH_TOOL_NAME in AGENT_SYSTEM
    assert f"up to {MAX_SEARCHES} times" in AGENT_SYSTEM
    assert f'reply exactly "{NOT_FOUND_REPLY}"' in AGENT_SYSTEM


def test_agent_prompt_example_matches_what_the_tool_really_returns():
    # The example shows a search that finds nothing: it must be the tool's own reply.
    assert f"Results: {NO_PASSAGES}" in AGENT_SYSTEM
    # And a found excerpt in the tool's own format, with its file and pages.
    seen = SeenChunks()
    one = ChunkHit("s:0", "Calibration must be repeated every 6 months, or after any "
                   "firmware update.", "s", "sensor-guide.pdf", 4, 4, 0.9)
    text = run_search("sensor calibration interval", lambda q: [one], seen)
    assert f"Results:\n{text}\nAnswer:" in AGENT_SYSTEM


def test_answer_request_tagged_excerpts():
    _, messages = answer_request("q", "q", HITS[:2], [], tagged=True)
    content = messages[-1]["content"]
    assert content.startswith("Passages:\n\n<chunk-S1>\nf1.pdf, page 1\nchunk text 1\n</chunk-S1>")
    assert "<chunk-S2>\nf2.pdf, page 2\nchunk text 2\n</chunk-S2>" in content
    assert "[S1]" not in content and content.endswith("Question: q")
