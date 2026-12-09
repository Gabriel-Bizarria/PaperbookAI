from paperbookai.ingest import CHUNK_OVERLAP, CHUNK_TOKENS, chunk_pages
from paperbookai.tokens import encode


def words(n: int) -> str:
    return "hello" + " hello" * (n - 1)


def lengths(chunks):
    return [len(encode(c.text)) for c in chunks]


def test_words_helper_gives_exact_token_counts():
    for n in (1, 300, 1000):
        assert len(encode(words(n))) == n


def test_no_pages_gives_no_chunks():
    assert chunk_pages([]) == []


def test_short_page_is_one_chunk():
    chunks = chunk_pages([(1, words(100))])
    assert len(chunks) == 1
    assert chunks[0].text == words(100)
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 1)


def test_exactly_one_window():
    assert len(chunk_pages([(1, words(CHUNK_TOKENS))])) == 1


def test_window_reaching_end_stops():
    step = CHUNK_TOKENS - CHUNK_OVERLAP
    assert lengths(chunk_pages([(1, words(step + CHUNK_TOKENS))])) == [CHUNK_TOKENS] * 2


def test_short_tail_chunk():
    step = CHUNK_TOKENS - CHUNK_OVERLAP
    total = 2 * step + 100
    assert lengths(chunk_pages([(1, words(total))])) == [CHUNK_TOKENS, CHUNK_TOKENS, 100]


def test_overlap_is_50_tokens():
    c = chunk_pages([(1, words(1000))])
    assert CHUNK_OVERLAP == 50
    assert encode(c[0].text)[-50:] == encode(c[1].text)[:50]


def test_chunk_crossing_pages():
    c = chunk_pages([(1, words(250)), (2, words(250))])
    assert len(c) == 2
    assert [(x.page_start, x.page_end) for x in c] == [(1, 2), (2, 2)]


def test_page_numbers_kept_when_pages_skipped():
    c = chunk_pages([(1, words(300)), (3, words(300))])
    assert (c[0].page_start, c[0].page_end) == (1, 3)


def test_special_token_text_is_chunked():
    c = chunk_pages([(1, "intro <|endoftext|> outro " * 5)])
    assert "<|endoftext|>" in c[0].text
