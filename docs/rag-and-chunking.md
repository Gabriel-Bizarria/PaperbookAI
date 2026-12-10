# RAG and chunking decisions

This note records how the retrieval settings in PaperbookAI were chosen: chunk size, splitting strategy, tokenizer, embedding model, distance metric and the not-found cutoff. Every number comes from `CLAUDE.md`, the code or the test data. Where a number is not written down anywhere in the repo, this note says "not recorded". The first RAG baseline run was a manual paid run, and its full output was not saved.

## The evaluation set

- File: `tests/data/rag_eval/questions.json`. It holds 31 questions over two PDFs in `tests/data/pdfs/`:
  - `attention_is_all_you_need_article.pdf` (15 answerable questions)
  - `comprehensive_overview_of_llms.pdf` (12 answerable questions)
- 27 questions are answerable. Each names the PDF and the 1-based PDF page(s) that hold the answer.
- 4 questions are out of scope: spaghetti, the capital of Australia, Python list comprehensions (all unrelated), and how convolutional networks classify ImageNet (same field, not covered by the documents).
- Both PDFs go into one collection, as they would in one notebook.
- A retrieval is a hit when one of the top 5 chunks comes from the expected PDF and covers an expected page. Rank is the position of the first such chunk.
- Code: `tests/test_rag_eval.py`, `tests/rag_cases.py`. The harness reports hit rate at 5, rank-1 count, MRR, the lowest best-similarity among answerable questions, and the highest among out-of-scope ones.

## Experiment 1: chunk size, 350 vs 500 tokens (overlap 50)

- Question: which window size puts the right chunk first more often, and separates answerable from out-of-scope questions better?
- Method: chunk both PDFs with the app's token windows at each size, embed with `text-embedding-3-large`, retrieve the top 5 per question, and compare.
- Dataset: 27 answerable questions, 4 out of scope.
- Result: the right chunk ranked first for 23 of 27 questions at 350 tokens and 20 of 27 at 500. Answerable and out-of-scope similarities also separated more at 350.
- Decision: 350-token chunks with 50-token overlap (`CHUNK_TOKENS`, `CHUNK_OVERLAP` in `src/paperbookai/ingest.py`).
- Caveats:
  - Hit rate at 5, MRR, chunk counts and the similarity gap for 500 are not recorded.
  - Only one size pair was compared. Overlap was fixed at 50 and never varied.
  - The 3-question difference is small. The set was not repeated or tested for significance.
  - Chunks may cross page boundaries, so `page_start` and `page_end` can differ. That is why citations carry a page range.

## Experiment 2: heading-first splitting

- Question: does splitting at Markdown headings first, then cutting long sections to 350 tokens, retrieve better than plain windows?
- Method: `section_chunks` in `tests/rag_chunkers.py`. It splits at `#` headings and merges a section into the next one until it has at least 100 tokens. Long sections are then cut into 350-token windows with 50 overlap. The `sec350h` variant also puts the section heading on every window after the first.
- Dataset: the same 31 questions.
- Result: "no further gain" (`CLAUDE.md`). The numbers are not recorded.
- Decision: keep plain token windows. The heading splitter lives only in the tests and the app does not use it.
- Caveats:
  - It is not recorded whether `sec350h` was also run.
  - The PDF-to-Markdown headings come from `pymupdf4llm` and may be noisy, so this tests heading detection as much as the idea.

## Experiment 3: tokenizer

- Question: how should chunk size be counted?
- Decision: count tokens with `cl100k_base`, loaded from a bundled file (`src/paperbookai/data/cl100k_base.tiktoken`) through `paperbookai.tokens`. The code never calls `tiktoken.get_encoding`, so no download or cache is needed. The file's sha256 is checked at load.
- Caveats:
  - No experiment compared tokenizers. `cl100k_base` is the OpenAI encoding family, used here as a size measure, so counts are approximate for the embedding model.
  - The licence of the bundled file is an open item in `CLAUDE.md`.

## Experiment 4: embedding model

- Decision: `text-embedding-3-large`, 3072 dimensions, pinned by exact name (`EMBEDDING_MODEL` in `src/paperbookai/models.py`) and stored per notebook. Changing it requires `/reindex`.
- Result: no comparison against another embedding model is recorded in the repo, and no reason for the choice is written down.
- Caveat: all results in this note are for this one model.

## Experiment 5: distance metric

- Decision: one ChromaDB collection per notebook, created with cosine distance (`configuration={"hnsw": {"space": "cosine"}}` in `src/paperbookai/storage/vectors.py`). Similarity is `1 - distance`.
- Reason (from `CLAUDE.md`): the ChromaDB default is squared L2, and the not-found cutoff needs a similarity scale.
- Caveats:
  - Cosine and squared L2 were not compared on retrieval quality.
  - Any future retriever must score hits on the same cosine-similarity scale, or the cutoff logic must change (see `src/paperbookai/retrieval.py`).

## Experiment 6: the not-found cutoff (0.25)

- Question: below what best-chunk similarity should the search tool say "No relevant passages were found" so the model replies "not found in this notebook"?
- Method: run the baseline at 350-token chunks and record the best similarity per question (`tests/test_rag_eval.py` prints it).
- Dataset: 27 answerable, 4 out of scope.
- Result, with 350-token chunks:

| Group | Best similarity |
| --- | --- |
| Unrelated out-of-scope questions | up to 0.18 |
| Same-field out-of-scope question (the CNN/ImageNet one) | 0.30 |
| Every answerable question | at least 0.37 |

- Decision: `NOT_FOUND_CUTOFF = 0.25`, which sits in the gap between 0.18 and 0.37.
- Behaviour: the same-field question scores 0.30, so it passes the cutoff. The model then sees the excerpts and refuses on its own (see the prompt evaluation in `docs/prompt-evaluation.html`). The cutoff only catches clearly unrelated questions.
- Caveats:
  - The gap is wide but rests on only 4 out-of-scope questions, 3 of them unrelated.
  - The question behind "up to 0.18" and the question behind "at least 0.37" are not recorded. Some saved top-5 excerpts in `tests/data/prompt_eval/excerpts.json` carry similarities in the high 0.30s.
  - The exact 0.25 was a pick inside the gap, not an optimised value. No other cutoff was tested.

## How to reproduce

Free (no network):

```
uv sync
uv run pytest
```

Paid (calls Fuel iX embeddings; needs `FUELIX_API_KEY`):

```
# RAG baseline at the app's chunk size (350)
PAPERBOOKAI_LIVE=1 uv run pytest tests/test_rag_eval.py -s

# Compare chunk sizes and heading-first splitting in one run
PAPERBOOKAI_LIVE=1 PAPERBOOKAI_RAG_CHUNKERS=350,500,sec350,sec350h uv run pytest tests/test_rag_eval.py -s
```

The second command prints a table with hit rate at 5, rank-1 count, MRR, weakest answerable similarity, strongest out-of-scope similarity and the gap for each strategy. The chunker values mean: a number is the app's windows at that size, `sec<N>` is headings first then windows, and `sec<N>h` adds the heading to each window.

Results may differ a little from the recorded baseline, since PyMuPDF and embedding output can change between versions.

## Limitations

- Small set: 27 answerable and 4 out-of-scope questions over two English academic PDFs. Differences of a few questions (23 vs 20) are suggestive, not statistically solid.
- No saved baseline output, so most numbers cannot be re-checked without a paid rerun.
- Semantic search only. Exact terms, numbers and names (for example GPU counts) can rank poorly. A BM25 or hybrid retriever is deliberately not built in v1.
- Tables: PDF tables become Markdown text and are cut by token count, not by row. Splitting tables by rows is an undecided refinement.
- No OCR. Scanned pages with under about 100 characters are skipped.
- Retrieval quality was measured by page hit, not by whether the chunk actually contains the answer. Page ranges are wide when a chunk crosses a page boundary.
- Out-of-scope coverage is thin, and the cutoff only separates unrelated questions. Same-field questions rely on the model refusing.
- Page numbers are PDF positions counting from 1, not printed page numbers.
