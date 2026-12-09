from paperbookai.ask import (
    EMPTY_QUERY,
    NO_PASSAGES,
    SEARCH_TOOL,
    SeenChunks,
    run_search,
)
from paperbookai.storage.vectors import ChunkHit


def hit(n, similarity=0.8, page=None):
    return ChunkHit(
        id=f"s{n}:0",
        text=f"chunk text {n}",
        source_id=f"s{n}",
        filename=f"f{n}.pdf",
        page_start=page or n,
        page_end=page or n,
        similarity=similarity,
    )


class Retrieve:
    """A `retrieve(query)` function that returns fixed hits and records the queries."""

    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def __call__(self, query):
        self.queries.append(query)
        return self.hits


def retriever(hits):
    return Retrieve(hits)


def test_tool_definition_asks_for_a_query_string():
    assert SEARCH_TOOL["name"] == "search_notebook"
    assert SEARCH_TOOL["input_schema"]["required"] == ["query"]
    assert SEARCH_TOOL["input_schema"]["properties"]["query"]["type"] == "string"


def test_search_returns_numbered_excerpts_with_file_and_pages():
    seen = SeenChunks()
    text = run_search("  dropout  ", retriever([hit(1), hit(2)]), seen)

    assert text == "[S1] f1.pdf, page 1\nchunk text 1\n\n[S2] f2.pdf, page 2\nchunk text 2"
    assert seen.hits == (hit(1), hit(2))


def test_search_passes_the_trimmed_query_to_the_retriever():
    retrieve = retriever([hit(1)])
    run_search("  dropout  ", retrieve, SeenChunks())
    assert retrieve.queries == ["dropout"]


def test_search_below_the_cutoff_finds_nothing_and_numbers_nothing():
    seen = SeenChunks()
    assert run_search("q", retriever([hit(1, similarity=0.2)]), seen) == NO_PASSAGES
    assert seen.hits == ()


def test_search_at_the_cutoff_passes():
    assert run_search("q", retriever([hit(1, similarity=0.25)]), SeenChunks()) != NO_PASSAGES


def test_search_without_hits_finds_nothing():
    assert run_search("q", retriever([]), SeenChunks()) == NO_PASSAGES


def test_blank_or_non_text_query_is_an_error_and_does_not_search():
    retrieve = retriever([hit(1)])
    seen = SeenChunks()

    for bad in ("", "   ", None, 7, ["x"]):
        assert run_search(bad, retrieve, seen) == EMPTY_QUERY

    assert retrieve.queries == []


def test_second_search_continues_numbers_and_keeps_a_repeated_chunk_number():
    seen = SeenChunks()
    run_search("a", retriever([hit(1), hit(2)]), seen)
    text = run_search("b", retriever([hit(2), hit(3)]), seen)

    assert text.startswith("[S2] f2.pdf")
    assert "[S3] f3.pdf" in text
    assert seen.hits == (hit(1), hit(2), hit(3))
