from rag_chunkers import section_chunks

from paperbookai.tokens import count_tokens

BODY = "word " * 150


def test_a_heading_starts_a_new_chunk():
    pages = [(1, f"## One\n\n{BODY}\n\n## Two\n\n{BODY}")]
    chunks = section_chunks(pages, size=350)
    assert len(chunks) == 2
    assert chunks[0].text.startswith("## One")
    assert chunks[1].text.startswith("## Two")


def test_a_tiny_section_is_merged_into_the_next():
    pages = [(1, f"## Tiny\n\nshort\n\n## Real\n\n{BODY}")]
    chunks = section_chunks(pages, size=350)
    assert len(chunks) == 1
    assert "## Tiny" in chunks[0].text and "## Real" in chunks[0].text


def test_a_long_section_is_cut_into_overlapping_windows():
    pages = [(1, "## Long\n\n" + "word " * 700)]
    chunks = section_chunks(pages, size=350, overlap=50)
    assert len(chunks) > 2
    assert all(count_tokens(c.text) <= 350 for c in chunks)


def test_pages_are_tracked_across_a_section():
    pages = [(1, f"## One\n\n{BODY}"), (2, "x " * 100), (3, f"## Two\n\n{BODY}")]
    chunks = section_chunks(pages, size=1000)
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 2)
    assert (chunks[1].page_start, chunks[1].page_end) == (3, 3)


def test_heading_prefix_goes_on_later_windows_only():
    pages = [(1, "## Long\n\n" + "word " * 700)]
    chunks = section_chunks(pages, size=350, heading_prefix=True)
    assert chunks[0].text.count("## Long") == 1
    assert all(c.text.startswith("## Long") for c in chunks)
