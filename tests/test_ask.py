import logging
from pathlib import Path

import httpx2
import pymupdf
import pytest
from fakes import FakeChat, FakeEmbedder, StreamEnd, StreamText, search_script, stream_script

from paperbookai.config import AppConfig, FuelixConfig
from paperbookai.core import Paperbook
from paperbookai.errors import AnswerCutOff, InvalidQuestion, ReindexNeeded
from paperbookai.llm import FuelixError, FuelixLLM
from paperbookai.ask import EMPTY_QUERY, NO_PASSAGES
from paperbookai.models import (
    MAX_SEARCHES,
    NOT_FOUND_REPLY,
    AnswerDone,
    AnswerSources,
    Citation,
    SearchStarted,
    Source,
    TextDelta,
)
from paperbookai.storage.vectors import ChunkHit

ATTN = Path(__file__).parent / "data" / "pdfs" / "attention_is_all_you_need_article.pdf"
TEXT = "The quick brown fox jumps over the lazy dog. " * 6
SSE = (Path(__file__).parent / "data" / "fuelix_stream.sse").read_text()
# The recorded stream up to and including its first text delta ("1\n2\n3\n4").
SSE_FIRST_TEXT = "event: content_block_delta".join(SSE.split("event: content_block_delta")[:2])


def make_pdf(path: Path, texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 770), text)
    path.write_bytes(doc.tobytes())
    return path


class QueryRetriever:
    """Returns the hits chosen for each query, and records the queries."""

    def __init__(self, by_query: dict[str, list[ChunkHit]]) -> None:
        self.by_query = by_query
        self.queries: list[str] = []

    def retrieve(self, notebook, query, k):
        self.queries.append(query)
        return list(self.by_query[query])


class StubRetriever:
    """Returns chosen hits and records each query."""

    def __init__(self, hits: list[ChunkHit]) -> None:
        self.hits = hits
        self.queries: list[str] = []

    def retrieve(self, notebook, query, k):
        self.queries.append(query)
        return list(self.hits)


@pytest.fixture
def config(tmp_path):
    return AppConfig(fuelix=FuelixConfig(api_key="k", base_url="https://fx.test"),
                     data_dir=tmp_path / "pb", log_level="INFO")


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def chat():
    return FakeChat()


@pytest.fixture
def book(config, embedder, chat):
    with Paperbook.open(config, embedder=embedder, chat=chat) as b:
        yield b


@pytest.fixture
def nb(book):
    return book.create_notebook("Papers")


def ingest(book, nb) -> Source:
    """Add the Attention paper with fake embeddings, so the notebook has real chunks."""
    return book.add_pdf(nb.id, ATTN).source


def hit(src: Source, n: int, similarity: float = 0.9, text: str | None = None) -> ChunkHit:
    return ChunkHit(id=f"{src.id}:{n}", text=text or f"chunk text {n}", source_id=src.id,
                    filename=src.filename, page_start=n, page_end=n + 1,
                    similarity=similarity)


def stub(book, hits: list[ChunkHit]) -> StubRetriever:
    book._retriever = StubRetriever(hits)
    return book._retriever


def with_search(*scripts: list, query: str = "q") -> list[list]:
    """A search turn, then the scripted replies: what a model does when it looks first."""
    return [search_script(query), *scripts]


def final_prompt(call) -> str:
    _model, messages, _max_tokens, _system = call
    return messages[-1]["content"]


def test_first_question_searches_then_answers(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("Yes [S1]."))
    list(book.ask(nb.id, "What is attention?"))
    assert chat.message_calls == []
    assert len(chat.stream_calls) == 2
    model, messages, max_tokens, _system = chat.stream_calls[0]
    assert model == "claude-sonnet-5-5"
    assert max_tokens == 2048
    assert messages == [{"role": "user", "content": "Question: What is attention?"}]
    assert [t[0]["name"] for t in chat.stream_tools] == ["search_notebook"] * 2


def test_follow_up_sends_the_recent_turns_and_never_rewrites(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("It is a model [S1]."))
    chat.streams += with_search(stream_script("Eight [S1]."))
    list(book.ask(nb.id, "What is the Transformer?"))
    list(book.ask(nb.id, "How many heads does it use?"))
    assert chat.message_calls == []
    messages = chat.stream_calls[2][1]
    assert messages == [
        {"role": "user", "content": "What is the Transformer?"},
        {"role": "assistant", "content": "It is a model."},
        {"role": "user", "content": "Question: How many heads does it use?"},
    ]


def test_search_results_go_back_as_a_tool_result(book, nb, chat):
    src = ingest(book, nb)
    retriever = stub(book, [hit(src, 1), hit(src, 4)])
    chat.streams += with_search(stream_script("Yes [S2]."), query="  heads  ")
    list(book.ask(nb.id, "How many heads?"))
    assert retriever.queries == ["heads"]
    _model, messages, _max, _system = chat.stream_calls[1]
    assert messages[-2]["role"] == "assistant"
    assert messages[-2]["content"][0].type == "tool_use"
    result = messages[-1]["content"][0]
    assert messages[-1]["role"] == "user" and len(messages[-1]["content"]) == 1
    assert result["type"] == "tool_result" and result["tool_use_id"] == "tu1"
    assert result["content"] == (
        f"[S1] {src.filename}, pages 1-2\nchunk text 1\n\n"
        f"[S2] {src.filename}, pages 4-5\nchunk text 4"
    )


def test_two_searches_share_one_numbering(book, nb, chat):
    src = ingest(book, nb)
    by_query = {"a": [hit(src, 1), hit(src, 2)], "b": [hit(src, 2), hit(src, 9)]}
    book._retriever = QueryRetriever(by_query)
    chat.streams += [search_script("a"), search_script("b"), stream_script("Both [S1] [S3].")]
    events = list(book.ask(nb.id, "Compare?"))
    second = chat.stream_calls[2][1][-1]["content"][0]["content"]
    assert second.startswith(f"[S2] {src.filename}, pages 2-3")
    assert f"[S3] {src.filename}, pages 9-10" in second
    assert [(c.number, c.page_start) for c in events[-2].citations] == [(1, 1), (3, 9)]


def test_parallel_searches_answer_every_tool_use(book, nb, chat):
    src = ingest(book, nb)
    book._retriever = QueryRetriever({"a": [hit(src, 1)], "b": [hit(src, 2)]})
    chat.streams += [search_script("a", "b"), stream_script("Done [S1] [S2].")]
    list(book.ask(nb.id, "Compare?"))
    results = chat.stream_calls[1][1][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu1", "tu2"]
    assert results[0]["content"].startswith("[S1]") and results[1]["content"].startswith("[S2]")


def test_each_search_is_announced_before_its_result_is_used(book, nb, chat):
    src = ingest(book, nb)
    book._retriever = QueryRetriever({"a": [hit(src, 1)], "b": [hit(src, 2)]})
    chat.streams += [search_script("a", "b"), stream_script("Done [S1].")]
    events = list(book.ask(nb.id, "Compare?"))
    assert events[:3] == [SearchStarted("a"), SearchStarted("b"), TextDelta("Done [S1].")]


def test_unknown_tool_gets_an_error_result_and_no_search_event(book, nb, chat):
    ingest(book, nb)
    bad = stream_script(stop_reason="tool_use", tool_uses=(("x1", "delete_all", {}),))
    chat.streams += [bad, stream_script("Sorry.")]
    events = list(book.ask(nb.id, "q?"))
    result = chat.stream_calls[1][1][-1]["content"][0]
    assert result["is_error"] is True and "delete_all" in result["content"]
    assert not any(isinstance(e, SearchStarted) for e in events)


def test_blank_query_gets_an_error_result_and_no_search_event(book, nb, chat):
    ingest(book, nb)
    chat.streams += [search_script("   "), stream_script("Sorry.")]
    events = list(book.ask(nb.id, "q?"))
    result = chat.stream_calls[1][1][-1]["content"][0]
    assert result["content"] == EMPTY_QUERY and result["is_error"] is True
    assert not any(isinstance(e, SearchStarted) for e in events)


def test_searches_past_the_limit_in_one_reply_get_an_error_result(book, nb, chat):
    src = ingest(book, nb)
    queries = [f"q{n}" for n in range(MAX_SEARCHES + 1)]
    retriever = QueryRetriever({q: [hit(src, n)] for n, q in enumerate(queries, 1)})
    book._retriever = retriever
    chat.streams += [search_script(*queries), stream_script("Done [S1].")]
    events = list(book.ask(nb.id, "Many?"))
    results = chat.stream_calls[1][1][-1]["content"]
    assert len(results) == MAX_SEARCHES + 1
    assert not any("is_error" in r for r in results[:-1])
    assert results[-1]["is_error"] is True and "limit" in results[-1]["content"]
    assert retriever.queries == queries[:-1]  # the extra search never ran
    assert sum(isinstance(e, SearchStarted) for e in events) == MAX_SEARCHES


def test_text_before_a_search_is_kept_with_a_gap(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += [search_script("q", pieces=("Looking.",)), stream_script("Found [S1].")]
    events = list(book.ask(nb.id, "q?"))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Looking.", "\n\n", "Found [S1]."]
    assert book.list_messages(nb.id)[-1].text == "Looking.\n\nFound [S1]."


def test_not_found_is_judged_on_the_last_reply_only(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1, similarity=0.05)])
    chat.streams += [search_script("q", pieces=("Let me look.",)), stream_script(NOT_FOUND_REPLY)]
    events = list(book.ask(nb.id, "q?"))
    assert events[-2] == AnswerSources((), False)  # not flagged uncited
    assert book.list_messages(nb.id)[-1].text == f"Let me look.\n\n{NOT_FOUND_REPLY}"


def test_an_empty_final_reply_is_cut_off_and_saves_nothing(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script(""))
    with pytest.raises(AnswerCutOff, match="no answer"):
        list(book.ask(nb.id, "q?"))
    assert book.list_messages(nb.id) == []


def test_hits_are_logged_even_when_a_later_round_fails(book, nb, chat, caplog):
    src = ingest(book, nb)
    stub(book, [hit(src, 1), hit(src, 2)])
    chat.streams += [search_script("q"), [StreamText("x"), FuelixError("boom")]]
    with caplog.at_level(logging.INFO, logger="paperbookai.core"):
        collect_until(FuelixError, book.ask(nb.id, "q?"))
    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Ask ")]
    assert "outcome=failed" in line and "searches=1" in line and "hits=2" in line


def test_searching_stops_after_the_limit_and_the_last_round_has_no_tool(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += [search_script("q")] * MAX_SEARCHES + [stream_script("Enough [S1].")]
    list(book.ask(nb.id, "q?"))
    assert len(chat.stream_calls) == MAX_SEARCHES + 1
    assert all(t is not None for t in chat.stream_tools[:-1])
    assert chat.stream_tools[-1] is not None  # the history holds tool_use blocks
    assert chat.stream_choices[-1] == {"type": "none"}
    assert all(c is None for c in chat.stream_choices[:-1])


def test_still_searching_on_the_last_round_is_cut_off(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += [search_script("q")] * (MAX_SEARCHES + 1)
    with pytest.raises(AnswerCutOff):
        list(book.ask(nb.id, "q?"))
    assert book.list_messages(nb.id) == []


def test_a_search_turn_cut_off_by_max_tokens_saves_nothing(book, nb, chat):
    ingest(book, nb)
    chat.streams += [stream_script("Looking", stop_reason="max_tokens")]
    with pytest.raises(AnswerCutOff):
        list(book.ask(nb.id, "q?"))
    assert book.list_messages(nb.id) == []


def test_search_below_cutoff_tells_the_model_nothing_was_found(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1, similarity=0.05)])
    chat.streams += [search_script("capital of France"), stream_script(NOT_FOUND_REPLY)]
    events = list(book.ask(nb.id, "What is the capital of France?"))
    assert chat.stream_calls[1][1][-1]["content"][0]["content"] == NO_PASSAGES
    saved = book.list_messages(nb.id)
    assert events == [SearchStarted("capital of France"), TextDelta(NOT_FOUND_REPLY),
                      AnswerSources((), False), AnswerDone(saved[1])]
    assert [m.role for m in saved] == ["user", "assistant"]
    assert saved[1].text == NOT_FOUND_REPLY
    assert saved[1].citations == ()


def test_empty_notebook_makes_no_calls(book, nb, chat, embedder):
    events = list(book.ask(nb.id, "Anything here?"))
    assert embedder.calls == []
    assert chat.message_calls == [] and chat.stream_calls == []
    assert events[0] == TextDelta(NOT_FOUND_REPLY)
    assert events[1] == AnswerSources((), False)
    assert len(book.list_messages(nb.id)) == 2


def test_hit_without_source_row_is_dropped(book, nb, chat):
    src = ingest(book, nb)
    ghost = Source(id="f" * 32, notebook_id=nb.id, kind="pdf", filename="gone.pdf",
                   sha256="0", pages=1, skipped_pages=(), created_at="x")
    stub(book, [hit(ghost, 1, 0.95, "ghost chunk"), hit(src, 2, 0.9, "real chunk")])
    chat.streams += with_search(stream_script("Yes [S1]."))
    events = list(book.ask(nb.id, "What is attention?"))
    found = chat.stream_calls[1][1][-1]["content"][0]["content"]
    assert found.startswith("[S1] attention_is_all_you_need_article.pdf")
    assert "real chunk" in found
    assert "ghost chunk" not in found and "gone.pdf" not in found and "[S2]" not in found
    assert events[-2].citations[0].source_id == src.id


def test_full_answer_events_and_saved_citations(book, nb, chat):
    src = ingest(book, nb)
    hits = [hit(src, 1, 0.9), hit(src, 4, 0.8), hit(src, 7, 0.7)]
    stub(book, hits)
    chat.streams += with_search(stream_script("Uses 8 ", "heads [S2]."))
    events = list(book.ask(nb.id, "How many heads?"))
    assert events[:3] == [SearchStarted("q"), TextDelta("Uses 8 "), TextDelta("heads [S2].")]
    expected = (Citation(source_id=src.id, filename=src.filename, page_start=4, page_end=5,
                         number=2),)
    assert events[3] == AnswerSources(expected, False)
    assert isinstance(events[4], AnswerDone) and len(events) == 5
    saved = book.list_messages(nb.id)
    assert [m.role for m in saved] == ["user", "assistant"]
    assert saved[0].text == "How many heads?" and saved[0].citations is None
    assert saved[1].text == "Uses 8 heads [S2]."
    assert saved[1].citations == expected
    assert saved[1].model == "claude-sonnet-5-5"
    assert events[4].message == saved[1]


def test_marker_split_across_pieces(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1), hit(src, 2)])
    chat.streams += with_search(stream_script("x [S", "2]"))
    events = list(book.ask(nb.id, "q?"))
    assert [c.number for c in events[-2].citations] == [2]


def test_uncited_answer_is_saved_and_flagged(book, nb, chat, caplog):
    src = ingest(book, nb)
    stub(book, [hit(src, n) for n in range(1, 6)])
    chat.streams += with_search(stream_script("see [12] and [S9]"))
    with caplog.at_level(logging.WARNING, logger="paperbookai.core"):
        events = list(book.ask(nb.id, "What does it say?"))
    assert events[-2] == AnswerSources((), True)
    saved = book.list_messages(nb.id)
    assert saved[1].text == "see [12] and [S9]" and saved[1].citations == ()
    warnings_ = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert warnings_
    assert not any("see [12]" in r.getMessage() for r in warnings_)

    chat.streams += with_search(stream_script("Not found in this notebook."))
    events = list(book.ask(nb.id, "What else?"))
    assert events[-2] == AnswerSources((), False)
    assert book.list_messages(nb.id)[-1].model == "claude-sonnet-5-5"


def collect_until(error, gen):
    events = []
    with pytest.raises(error):
        for event in gen:
            events.append(event)
    return events


def test_max_tokens_raises_cut_off_and_saves_nothing(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("Part one ", "part two", stop_reason="max_tokens"))
    events = collect_until(AnswerCutOff, book.ask(nb.id, "q?"))
    assert events == [SearchStarted("q"), TextDelta("Part one "), TextDelta("part two")]
    assert book.list_messages(nb.id) == []
    assert chat.closed_streams == 2  # the search turn and the answer


def test_unknown_stop_reason_raises_cut_off(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams.append([StreamText("Hello [S1]"),
                         StreamEnd(model="claude-sonnet-5-5", usage={}, stop_reason=None)])
    collect_until(AnswerCutOff, book.ask(nb.id, "q?"))
    assert book.list_messages(nb.id) == []


def test_fuelix_error_mid_stream_saves_nothing(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams.append([StreamText("partial"), FuelixError("boom")])
    events = collect_until(FuelixError, book.ask(nb.id, "q?"))
    assert events == [TextDelta("partial")]
    assert book.list_messages(nb.id) == []
    assert chat.closed_streams == 1


def test_keyboard_interrupt_mid_stream_saves_nothing(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams.append([StreamText("partial"), KeyboardInterrupt()])
    collect_until(KeyboardInterrupt, book.ask(nb.id, "q?"))
    assert book.list_messages(nb.id) == []
    assert chat.closed_streams == 1


class BreakingBody(httpx2.SyncByteStream):
    """An SSE body that sends `chunks`, then raises `error` as if from the socket."""

    def __init__(self, chunks: list[str], error: BaseException) -> None:
        self.chunks = chunks
        self.error = error
        self.closed = False

    def __iter__(self):
        yield from (chunk.encode() for chunk in self.chunks)
        raise self.error

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def sdk_book(config, embedder):
    """A Paperbook whose chat is a real FuelixLLM; each stream request gets the next body."""
    bodies: list[BreakingBody] = []
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(200, stream=bodies[len(requests) - 1],
                               headers={"content-type": "text/event-stream"})

    llm = FuelixLLM(config.fuelix,
                    anthropic_http=httpx2.Client(transport=httpx2.MockTransport(handler)),
                    sleep=lambda seconds: None)
    try:
        with Paperbook.open(config, embedder=embedder, chat=llm) as b:
            yield b, bodies, requests
    finally:
        llm.close()


def test_keyboard_interrupt_closes_stream(sdk_book):
    book, bodies, requests = sdk_book
    nb = book.create_notebook("Papers")
    stub(book, [hit(ingest(book, nb), 1)])
    bodies.append(BreakingBody([SSE_FIRST_TEXT], KeyboardInterrupt()))
    events = collect_until(KeyboardInterrupt, book.ask(nb.id, "q?"))
    assert events == [TextDelta("1\n2\n3\n4")]
    assert bodies[0].closed  # the HTTP response was released
    assert len(requests) == 1
    assert book.list_messages(nb.id) == []


def test_error_after_text_saves_nothing_shows_text_once(sdk_book):
    book, bodies, requests = sdk_book
    nb = book.create_notebook("Papers")
    stub(book, [hit(ingest(book, nb), 1)])
    bodies.append(BreakingBody([SSE_FIRST_TEXT], httpx2.ReadError("dropped")))
    events = collect_until(FuelixError, book.ask(nb.id, "q?"))
    assert events == [TextDelta("1\n2\n3\n4")]  # shown once: never retried after text
    assert len(requests) == 1
    assert bodies[0].closed
    assert book.list_messages(nb.id) == []


def test_closing_generator_early_saves_nothing_and_closes_stream(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("one ", "two [S1]"))
    gen = book.ask(nb.id, "q?")
    assert [next(gen), next(gen)] == [SearchStarted("q"), TextDelta("one ")]
    gen.close()
    assert book.list_messages(nb.id) == []
    assert chat.closed_streams == 2  # the search turn and the answer


def test_closing_after_last_text_saves_nothing(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("one ", "two [S1]"))
    gen = book.ask(nb.id, "q?")
    assert [next(gen) for _ in range(3)] == [
        SearchStarted("q"), TextDelta("one "), TextDelta("two [S1]")
    ]
    gen.close()
    assert book.list_messages(nb.id) == []
    assert chat.closed_streams == 2  # the search turn and the answer


def test_empty_question_rejected(book, nb, chat):
    gen = book.ask(nb.id, "   ")  # a generator: nothing runs until the first next()
    with pytest.raises(InvalidQuestion):
        next(gen)
    assert chat.stream_calls == [] and book.list_messages(nb.id) == []


def test_model_mismatch_needs_reindex(book, nb, chat):
    book._db._conn.execute("UPDATE notebook SET embedding_model = 'old-model' WHERE id = ?",
                           (nb.id,))
    with pytest.raises(ReindexNeeded):
        next(book.ask(nb.id, "q?"))
    assert chat.stream_calls == []


def test_non_ascii_question_kept(book, nb, chat):
    question = "Qual é a ideia principal do artigo?"
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("A atenção [S1]."))
    list(book.ask(nb.id, question))
    assert f"Question: {question}" in final_prompt(chat.stream_calls[0])
    saved = book.list_messages(nb.id)
    assert saved[0].text == question
    assert saved[0].text.encode("utf-8") == question.encode("utf-8")


def test_single_chunk_notebook_answers(book, nb, chat, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("paperbookai.ask.NOT_FOUND_CUTOFF", -1.0)
    src = book.add_pdf(nb.id, make_pdf(tmp_path / "one.pdf", [TEXT])).source
    assert len(book._vectors.query(nb.collection, [1.0] * 8, 100)) == 1
    chat.streams += with_search(stream_script("A fox [S1]."))
    with caplog.at_level(logging.WARNING):
        events = list(book.ask(nb.id, "What jumps?"))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    found = chat.stream_calls[1][1][-1]["content"][0]["content"]
    assert "[S1]" in found and "[S2]" not in found
    assert events[-2].citations[0].source_id == src.id


def test_no_text_at_info(book, nb, chat, caplog):
    question = "zebraquokka question?"
    follow_up = "and the platypus one?"
    chunk = "axolotl chunk text"
    answer = "pangolin answer"
    src = ingest(book, nb)
    stub(book, [hit(src, 1, text=chunk)])
    chat.streams += with_search(stream_script(answer, " [S1]"))
    chat.streams += with_search(stream_script(answer))  # uncited
    with caplog.at_level(logging.DEBUG):
        list(book.ask(nb.id, question))
        list(book.ask(nb.id, follow_up))
    loud = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any("answered" in m for m in loud)
    for text in (question, follow_up, chunk, answer):
        assert not any(text in m for m in loud), text
    quiet = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any(question in m for m in quiet)


def test_one_info_line_per_ask_including_failures(book, nb, chat, caplog):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += [*with_search(stream_script("ok [S1]")),
                     [StreamText("x"), FuelixError("boom")],
                     stream_script("cut", stop_reason="max_tokens"), stream_script("a", "b")]

    def ask_lines():
        return [r.getMessage() for r in caplog.records
                if r.name == "paperbookai.core" and r.levelno == logging.INFO
                and r.getMessage().startswith("Ask ")]

    with caplog.at_level(logging.INFO, logger="paperbookai.core"):
        list(book.ask(nb.id, "q1"))
        collect_until(FuelixError, book.ask(nb.id, "q2"))
        collect_until(AnswerCutOff, book.ask(nb.id, "q3"))
        gen = book.ask(nb.id, "q4")
        next(gen)
        gen.close()
    lines = ask_lines()
    assert len(lines) == 4
    for line, outcome in zip(lines, ("answered", "failed", "cut_off", "abandoned")):
        assert f"outcome={outcome}" in line
        assert nb.id in line


def test_closing_after_save_keeps_answer_and_outcome(book, nb, chat, caplog):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("ok [S1]"))
    gen = book.ask(nb.id, "q?")
    with caplog.at_level(logging.INFO, logger="paperbookai.core"):
        while not isinstance(next(gen), AnswerSources):
            pass
        gen.close()
    assert len(book.list_messages(nb.id)) == 2
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Ask ")]
    assert len(lines) == 1 and "outcome=answered" in lines[0]


def test_empty_stream_model_falls_back_to_answer_model(book, nb, chat):
    src = ingest(book, nb)
    stub(book, [hit(src, 1)])
    chat.streams += with_search(stream_script("Yes [S1].", model=""))
    list(book.ask(nb.id, "What is attention?"))
    saved = book.list_messages(nb.id)
    assert saved[-1].model == "claude-sonnet-5-5"
