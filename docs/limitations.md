# Known limitations

An honest list of what PaperbookAI does not do, has not verified, or has left open. Each item says whether it is a design limit or a gap in checking.

## Retrieval and content

- **Semantic search only.** Exact terms, rare names, numbers and codes can be missed because there is no keyword (BM25) component. The `Retriever` interface leaves room for one; it is not built.
- **No OCR.** Pages with under about 100 characters of text count as empty and are skipped. A scanned PDF with no text layer is rejected; a mixed one is indexed without its scanned pages (`/docs` shows which).
- **Tables are not split by rows.** Tables are chunked like any other text, so a long table can be cut mid-row or lose its header in later chunks. Undecided chunking refinements are waiting for more evaluation data.
- **Page numbers are PDF positions**, counted from 1, not the page numbers printed on the page.

## Evaluation

- **Small test set.** The prompt evaluation has 10 hard cases and 12 other cases; the live ask test has 2; the RAG question file has 31 entries (27 answerable, 4 out of scope); there are two PDFs in the test data. Differences between prompts of a few tenths of a point are within noise.
- **Single-run scores.** The agent evaluation numbers (grounded 4.88, correct 4.88, focused 4.25, refusal 5.00) come from one clean run graded by `claude-opus-5-5`. No repeated runs or variance were measured. The grader is a model, not a human.
- **No thresholds.** Until a baseline sets them, the RAG and integration tests print numbers without failing.
- **The 0.25 not-found cutoff** was set from the first baseline on this small set. Same-field questions outside the documents pass it and rely on Claude to refuse.

## The search loop

- **`tool_choice: none` is verified only against a fake.** After 4 search rounds the code sends `tool_choice: {"type": "none"}` (`core.py`), and tests assert this on a fake client. No live test checks that Fuel iX actually honours it. If it does not, the model could ask for another search and the answer is cut off.
- **Cost.** Every question costs at least two Sonnet calls plus one embedding call per search.

## Security and configuration

- **No warning for a non-HTTPS `FUELIX_BASE_URL`.** The config only strips a trailing slash. A `http://` value would send the API key unencrypted. (The key is at least taken only from the same place as the URL.)
- **Environment hiding assumes one thread.** Hiding `ANTHROPIC_*`/`OPENAI_*` changes `os.environ` briefly.
- **Debug logs contain prompts, chunks and answers.** Default `INFO` does not.

## Storage and lifecycle

- **The Chroma client is never closed.** `VectorStore` has no `close()`, and `Paperbook.close()` closes the database, the LLM client and the lock, but not the vector store. Process exit is relied on.
- **Sweep gap after a crash.** Deleting the last notebook removes the row first. If the process dies before the vectors and PDF folder are removed, the next start sees an empty database with leftovers, treats it as a possibly lost database, and deletes nothing (it warns). The leftovers stay until removed by hand.
- **Data is not portable.** No migration beyond `V1__initial.sql`; a planned Rust port will not open these data folders.

## Packaging and licences

- **Wheel contents not verified.** The tokenizer file (`.tiktoken`) and the migration (`.sql`) are read as package data. Tests run from the source tree; no test builds the wheel and installs it to check both files are included. If one is missing, `tokens.py` raises a "reinstall" error, and the database migration would fail.
- **PyMuPDF is AGPL.** No licence has been chosen for PaperbookAI (the README says so). This must be settled before sharing or shipping.
- **The `cl100k_base` file's licence is unchecked.** It is published by OpenAI for use with `tiktoken` (MIT); the terms for redistributing the file itself have not been confirmed.

## What I would do next

1. Add a live test (paid, opt-in) that forces the `tool_choice: none` path and confirms the API honours it.
2. Build the wheel, install it in a clean environment and check the tokenizer and migration load; add this as a test.
3. Decide the licence question: either replace PyMuPDF or pick a compatible licence; check the tokenizer file's terms.
4. Give `VectorStore` a `close()` and call it from `Paperbook.close()`.
5. Warn (or refuse) when `FUELIX_BASE_URL` is not `https://`, except for localhost.
6. Make the sweep gap safer, for example by recording a marker before deleting the last notebook so the sweep can tell a crash from a lost database.
7. Grow the evaluation set, run each evaluation several times, report the spread, and then set thresholds.
8. Try a keyword or hybrid retriever behind the `Retriever` interface and compare on the same set, including exact-term questions.
9. Try splitting tables by rows, judged by the RAG evaluation.
10. Consider OCR for scanned pages as a separate, optional step.
