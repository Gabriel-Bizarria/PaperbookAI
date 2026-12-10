# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

PaperbookAI (command `paperbookai`) is a local CLI. You keep notebooks, attach PDFs to them, and ask questions that are answered only from that notebook's documents, with file and page citations. Everything runs in one Python process. There is no server, no authentication and no OCR. Fuel iX (`https://api.fuelix.ai`) is the only remote service.

Sent to the API: chunk text (to embed it and as context for answers), questions, the search queries the model writes (embedded to find chunks), recent chat turns and prompts. Nothing else leaves the machine.

## Setup and commands

- Python 3.12, managed with `uv`; dependencies are pinned in the lock file.
- Runtime dependencies: `python-dotenv`, `pymupdf4llm`, `tiktoken`, `chromadb`, `anthropic`, `openai`, `questionary`, `prompt_toolkit`, `rich`. Dev: `pytest`.
- Sync dependencies: `uv sync`
- Run all tests: `uv run pytest`
- Run one test: `uv run pytest tests/test_config.py::test_default_base_url -v`
- Live checks (paid, call Fuel iX; skipped unless `PAPERBOOKAI_LIVE=1`): `PAPERBOOKAI_LIVE=1 uv run pytest -m live -s`
- Install the CLI: `uv tool install .` (entry point `paperbookai`). It checks the config, opens the data folder, prints the version and opens the notebook picker. It needs an interactive terminal.
- Type checks (clean today; neither tool is a project dependency, so `uvx` runs it): `uvx mypy --python-executable .venv/bin/python src tests` and `uvx pyright --pythonpath .venv/bin/python src`. No linter is configured: `uvx ruff check` with default rules reports 16 findings, mostly import order.

## Configuration

- Required: `FUELIX_API_KEY`. The CLI stops at startup with a message saying how to set it if it is missing.
- Optional: `FUELIX_BASE_URL` (default `https://api.fuelix.ai`), `PAPERBOOKAI_DATA_DIR` (default `~/.paperbookai`), `PAPERBOOKAI_LOG_LEVEL` (default `INFO`).
- Settings can go in a `.env` in the current folder (template under Configuration in `README.md`) or in `<data>/.env`. Lookup order: real environment variables, then `./.env`, then `<data>/.env`.
- `FUELIX_BASE_URL` is taken only from the same place as `FUELIX_API_KEY` (else the default), so another folder's `.env` cannot send the key to a different host.

## Architecture

The layers are CLI → core library → (storage, Fuel iX). **Only the core library reads the data folder or calls Fuel iX.** The CLI never touches storage or the network directly.

Layout of `src/paperbookai/`:

| Module | Holds |
| --- | --- |
| `cli.py` | Entry point |
| `config.py`, `datadir.py`, `logging_setup.py` | Settings, data folder, logging |
| `core.py` | The core library's public interface: notebooks, sources, chat history, ingest, ask |
| `models.py`, `errors.py` | Shared types, errors, model names, limits and the system prompts (`AGENT_SYSTEM`, `ANSWER_SYSTEM`) |
| `llm.py` | Fuel iX client |
| `tokens.py`, `data/cl100k_base.tiktoken` | Token counting with a bundled tokenizer file |
| `ingest.py` | PDF extraction and chunking |
| `ask.py`, `retrieval.py` | Prompt builders, the `search_notebook` tool and its executor, citation parsing and numbering, `Retriever` interface |
| `storage/` | `db.py` (SQLite), `vectors.py` (ChromaDB), `files.py` (PDF copies), `migrations/` |
| `ui/` | `style.py` (colours, `Core`/`Prompts` protocols), `answer.py` (streaming and history), `commands.py` (slash commands), `screens.py` (picker, chat loop, prompts) |

### CLI

`questionary` for the picker and dialogs, `prompt_toolkit` for the chat prompt, `Rich` for output; inline and styled like Claude Code. Colours are minimal: cyan markers, yellow warnings, red errors, everything else dim.

- Arrow-key notebook picker: open, create, and a "Delete a notebook" entry that asks for confirmation.
- Chat prompt with Tab completion and a dim hint while the line is empty; answers stream as live Markdown with their sources below.
- Slash commands:

| Command | Does |
| --- | --- |
| `/ask <question>` | Asks a question about the notebook's documents (text without a leading `/` is not sent) |
| `/add <path>` | Adds a PDF |
| `/docs` | Lists documents with page counts and skipped pages |
| `/remove <document>` | Removes a document, after a confirmation |
| `/reindex` | Re-embeds all the notebook's documents |
| `/back` | Returns to the picker |
| `/help` | Lists the commands |

Ctrl+C stops an answer without saving it: the CLI closes the `ask` generator and never resumes it. At an empty chat prompt Ctrl+C is ignored and Ctrl+D leaves the chat (like `/back`); in the picker and dialogs Ctrl+C or Ctrl+D cancels, and in the picker it quits. An unexpected error in a command is logged and shown as one line; the chat stays usable.

### Storage

- SQLite tables:
  - `notebook` (id, name, name_key, embedding_model, collection, created_at). `name_key` is the name in NFC and case-folded, unique, so names clash regardless of case. `collection` names the notebook's ChromaDB collection.
  - `source` (id, notebook_id, kind=`pdf`, filename, sha256, pages, skipped_pages, created_at).
  - `message` (id, notebook_id, role, text, citations, model, created_at).
- Schema versions use `PRAGMA user_version` and plain `.sql` migration files named the way Rust's `refinery` expects (`V1__initial.sql`).
- ChromaDB with **one collection per notebook**, created with **cosine** distance (the default is squared L2, and the not-found cutoff needs a similarity scale). Chunk id is `<source_id>:<n>`; metadata holds source_id, filename, page_start and page_end.
- Page numbers are positions in the PDF, counting from 1, not printed page numbers.
- PDF copies at `<data>/files/<notebook_id>/<source_id>.pdf`; logs at `<data>/logs/app.log`.
- SQLite is the source of truth. Deletes remove rows first, then vectors and files; once the row is gone, a failed cleanup is logged at WARNING and left to the sweep.
- A sweep at startup removes any collection, file or folder that no row points to, considering only names in the app's own formats (uuid-hex folders, `<uuid>.pdf`, `.<uuid>.pdf.tmp`; anything else under `files/` is left alone). Each removal is best-effort. If the database has no notebooks but orphans exist (probably a lost or replaced `paperbook.db`), the sweep deletes nothing and warns. The sweep also warns, without repairing, about sources whose PDF or chunks are missing.
- A lock on the data folder lets only one instance run at a time; a second one stops with "already running".

### Fuel iX client (`llm.py`, `FuelixLLM`)

- Built on the official `anthropic` SDK for `POST /v1/messages` and the `openai` SDK for `POST /v1/embeddings` (`encoding_format="float"`), both sending `Authorization: Bearer` with `FUELIX_API_KEY`.
- SDK env vars (`ANTHROPIC_*`, `OPENAI_*`) are hidden while the clients are built, so they never change the key, host or headers.
- Offers `messages.create`, `messages.stream` (`with … stream(...) as s:`, then `s.text_stream` and `s.get_final_message()`) and `embed`.
- Up to 3 retries on network errors, timeouts, 429 and 5xx. One-shot calls use the SDKs' own retries. Streams use the client's own retry loop, only before the first text, with waits of 0.5/1/2 s (or `retry-after`, at most 10 s). Never retry after text has arrived.
- Callers only ever see `FuelixError`.
- Embeddings go in batches of at most 128,000 tokens and 2,048 inputs.
- Each request logs one INFO line (model, latency, time to first text for streams, tokens, attempts, request id) and each retry a WARNING.

### Ingest (`/add`)

1. Refuse a PDF whose sha256 already exists in the notebook.
2. Extract Markdown per page with `pymupdf4llm`. Keep all content: headers, footers, footnotes and the References section. A page with under about 100 characters counts as empty. If every page is empty, reject the PDF; if only some are, index the rest and warn which pages were skipped.
3. Split into 350-token chunks with 50-token overlap (350 beat 500 in the first RAG baseline: right chunk ranked first for 23 of 27 questions instead of 20, and answerable and out-of-scope similarities separate more; heading-first splitting gave no further gain), counted with `cl100k_base` through `paperbookai.tokens` (the bundled file), never `tiktoken.get_encoding`. Chunks may cross page boundaries, which is why citations carry `page_start`/`page_end`.
4. Embed with `text-embedding-3-large` (3072 dimensions). Steps 1 to 4 run in memory and write nothing.
5. Write the PDF copy, then the chunks, then the `source` row last.
6. **All-or-nothing**: on any failure (Ctrl+C included) remove the row, the chunks and the PDF copy.

`/reindex` re-reads the stored PDFs into a new collection and swaps it in with one transaction. It refuses, naming the files, when a stored copy is missing or changed.

### Ask

`Paperbook.ask` is a generator of events: `SearchStarted(query)` for each search, `TextDelta`…, then the save, `AnswerSources(citations, uncited)`, `AnswerDone`. The model finds its own excerpts with one tool, so there is no rewrite step and no retrieval before its first reply.

1. A notebook with no documents replies "not found in this notebook" **without calling Claude**.
2. Otherwise send `claude-sonnet-5-5` the question and the last 3 turns (`ask_request`), with `AGENT_SYSTEM` and one tool, `search_notebook(query)`. It must search before answering, answer only from what the searches return, and cite file and page.
3. Each `tool_use` block runs `run_search`: embed the query and retrieve the top 5 chunks from the open notebook only. If the best similarity is below the cutoff, the result is "No relevant passages were found…" and the model is expected to reply "not found in this notebook". The cutoff is 0.25, set from the first RAG baseline run: unrelated questions scored up to 0.18 and every answerable one at least 0.37 with 350-token chunks; same-field questions outside the documents (0.30) pass and Claude refuses them.
4. The tool results go back as `tool_result` blocks (an unknown tool or a blank query gets an error result), after the model's own reply passed back unmodified, thinking blocks included. The loop runs at most `MAX_SEARCHES` (4) searches; a `tool_use` past that limit gets an error result instead of running. After 4 search rounds the next call must answer: the tool stays listed (the API requires it while the history holds `tool_use` blocks) but with `tool_choice: {"type": "none"}`. If the model still asks to search, the answer is cut off.
5. Answers cite with `[S<n>]` markers. `n` is the chunk's number in order of first sight within this answer (`SeenChunks`), shared across searches, and a chunk found again keeps its number. An answer with no valid marker whose last reply is not "not found" is flagged `uncited`.
6. Stream the answer and its sources, then save both to the chat. An answer interrupted by an error or Ctrl+C is **not** saved. A reply with `stop_reason == "max_tokens"` in any round is cut off: it is not shown or saved as complete. Text from every round is kept, with a blank line between rounds.

Each question now costs at least two Sonnet calls, even one outside the documents. Evidence: on the 10 hard cases (one clean run, graded by Opus) the app scored grounded 4.88, correct 4.88, focused 4.25, refusal 5.00, with 7/8 answerable right and 2/2 out of scope refused. That is within noise of the older prompt on saved excerpts, so the gain is flexibility (several searches for multi-part questions), not a measured score. `ANSWER_SYSTEM`, the prompt for excerpts handed to the model, stays for the prompt evaluation; its three worked examples were the only variant that corrected a false premise there. `AGENT_SYSTEM` has three worked examples of its own, and a test keeps them in step with the tool's real output.

## Invariants

- Pin exact model names (`text-embedding-3-large`, `claude-sonnet-5-5`, and `claude-opus-5-5` for the test grader). Never use aliases such as `claude-sonnet`.
- Fuel iX Claude replies can start with an empty `thinking` block. The answer text is only the `text` blocks (streamed `text_delta` events); `tool_use` blocks drive the search loop, and the whole reply content goes back unmodified. Log the `model` field from each reply.
- Vectors belong to the embedding model that made them. The model name is stored per notebook, and changing it requires `/reindex`.
- Notebooks are fully isolated, each with one persistent chat. Deleting a notebook or document removes its chunks, rows and PDF copy.
- Older chat turns than the last 3 are never sent.
- Retrieval is semantic only, behind one interface, so a BM25/hybrid retriever can be added later without touching the rest. Do not build it in v1.
- Notebook contents are modeled as `source` rows (PDF is the first `kind`), so other kinds can be added later.
- Fuel iX errors are shown as a plain message and the chat stays usable.
- Never log the API key. Prompt and chunk text appear only at debug level.
- Out of scope for now: MCP, tools other than `search_notebook`, agents beyond that one bounded search loop (nothing that fetches content from outside the notebook), servers, Android, OCR.

## Tests

There are four layers. Unit tests mock every Fuel iX call; CLI command tests run against a fake core.

| Layer | Checks | Network |
| --- | --- | --- |
| Unit | Chunking and page metadata, notebook isolation, SQLite, rejecting PDFs with no text, CLI commands | None |
| RAG | Top-5 hit rate on the expected page; weak matches for questions outside the docs | Embeddings |
| Prompt eval | Answers stay grounded, cite pages and say "not found" when context is missing (saved excerpts, `tests/test_prompt_eval.py`); the model searches, cites and refuses end to end (`tests/test_agent_eval.py`) | Claude |
| Integration | 10–15 end-to-end questions, graded by `claude-opus-5-5` against a reference answer and the expected page | Both |

Until a baseline run sets thresholds, the RAG and integration tests print their numbers without failing. Store the test data (PDFs, questions, expected pages, reference answers, prompt-eval cases) in a language-neutral format (JSON or YAML). It is the acceptance suite for a planned Rust port; the port will not open data folders made by the Python version.

## Build order

Each step is testable before the next.

1. `uv` project, entry point, config and logging
2. Fuel iX client
3. Storage and the notebook/document lifecycle
4. Ingest
5. Ask flow
6. CLI
7. Tests: unit tests land with each step; then RAG, prompt eval and integration, with a baseline run before any thresholds

## Open items

- PyMuPDF is AGPL. It needs a licensing decision before the tool is shared or shipped.
- The bundled `cl100k_base` file is published by OpenAI for use with MIT-licensed `tiktoken`; check its licence before the tool is shared.
- Undecided chunking refinements (splitting tables by rows, light normalisation): settle with data from the RAG evaluation. Until then, follow the Ingest section.
