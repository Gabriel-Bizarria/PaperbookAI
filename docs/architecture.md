# PaperbookAI architecture

PaperbookAI is a local CLI. You keep notebooks, attach PDFs, and ask questions
that are answered only from that notebook's documents, with file and page
citations. Everything runs in one Python process. The only remote service is
Fuel iX, used for embeddings and for the Claude model.

## Layers

```
CLI (ui/, cli.py)  ->  core (core.py)  ->  storage (SQLite, ChromaDB, PDF files)
                                       ->  Fuel iX (llm.py: Claude + embeddings)
```

Only `core.py` (class `Paperbook`) opens the data folder or talks to Fuel iX.
The CLI modules import the core, the shared types in `models.py`, and `errors.py`;
none of `cli.py` or `ui/` imports `storage`, `llm`, `chromadb` or `sqlite3`.
(`cli.py` does import `datadir.DataLayout`, but only to create the folder
before logging starts.)

Why this split:

- **One place for the rules.** Delete order, rollback, the not-found cutoff and
  the retry/limit logic live in one module, so the UI cannot bypass them.
- **A testable UI.** The CLI is written against a `Core` protocol
  (`ui/style.py`), so command tests run against a fake core with no network.
- **A privacy boundary.** What leaves the machine (chunk text, questions, the
  model's search queries, the last 3 chat turns, prompts) is decided in one place.
- **A portable core.** The core's public interface is the seam for the planned
  Rust port described in `CLAUDE.md`.

`Paperbook` takes its embedder and chat client as parameters (`Paperbook.open`
builds a `FuelixLLM` only for the parts not supplied), which is how unit tests
replace Fuel iX.

## Modules

| Module | Holds |
| --- | --- |
| `cli.py` | Entry point |
| `config.py`, `datadir.py`, `logging_setup.py` | Settings, data folder layout, logging |
| `core.py` | `Paperbook`: notebooks, sources, chat history, ingest, reindex, ask, startup sweep, process lock |
| `models.py`, `errors.py` | Shared dataclasses and events, error types, model names, limits, system prompts |
| `llm.py` | `FuelixLLM`: Anthropic SDK for `/v1/messages`, OpenAI SDK for `/v1/embeddings`, retries, embedding batching |
| `tokens.py` | Token counting with the bundled `cl100k_base` file |
| `ingest.py` | PDF text extraction, empty-page filter, chunking, embedding checks |
| `ask.py` | Prompt builders, the `search_notebook` tool and `run_search`, citation parsing and numbering (`SeenChunks`) |
| `retrieval.py` | `Retriever` protocol and `SemanticRetriever` (embed query, query Chroma) |
| `storage/db.py` | SQLite access and migrations |
| `storage/vectors.py` | ChromaDB wrapper |
| `storage/files.py` | PDF copies on disk |
| `ui/` | `style.py` (colours, `Core`/`Prompts` protocols), `answer.py` (streaming, history), `commands.py` (slash commands), `screens.py` (picker, chat loop) |

## Storage model

Everything lives under the data folder (default `~/.paperbookai`, created with
mode 0700):

```
paperbook.db                       SQLite: notebooks, sources, messages
chroma/                            ChromaDB persistent store
files/<notebook_id>/<source_id>.pdf   copies of the added PDFs
logs/app.log                       log file
.lock                              process lock
```

- **SQLite is the source of truth.** Tables `notebook`, `source` and `message`
  (`storage/migrations/V1__initial.sql`). Sources and messages reference their
  notebook with `ON DELETE CASCADE`; foreign keys are enabled and the journal
  mode is WAL. `(notebook_id, sha256)` is unique, so the same PDF cannot be
  added twice to one notebook. `notebook.name_key` is unique, which makes
  names clash regardless of case. Schema versions use `PRAGMA user_version`.
- **One ChromaDB collection per notebook**, created with cosine distance
  (`{"hnsw": {"space": "cosine"}}`). `ChunkHit.similarity` is `1 - distance`,
  which is the scale the not-found cutoff uses. Chroma's own embedding
  function is disabled; the app always supplies vectors.
- A chunk id is `<source_id>:<n>`. Its metadata is `source_id`, `filename`,
  `page_start`, `page_end`.
- The collection name is stored on the notebook row (`nb-<notebook_id>-<8 hex>`),
  so a reindex can build a new collection and switch to it.
- The embedding model name is stored per notebook. `add_pdf` and `ask` refuse
  to run when it differs from the current model and ask for `/reindex`.
- Notebooks are isolated: each has its own collection, files folder, sources
  and chat history.

Delete order is rows first, then vectors, then files. Once the row is gone the
delete has happened, so a failed cleanup is logged as a warning and left to
the startup sweep.

## Ingest pipeline (`/add`)

`Paperbook.add_pdf` calls `ingest.prepare` and then writes. Steps:

1. Read the file and compute its sha256. Refuse if the notebook already has it.
2. Extract Markdown per page with `pymupdf4llm` (OCR off). Encrypted, empty or
   unreadable PDFs are rejected.
3. Drop pages with fewer than 100 characters after stripping (`EMPTY_PAGE_CHARS`).
   If every page is dropped the PDF is rejected; otherwise the skipped page
   numbers are recorded on the source and reported.
4. Chunk into windows of 350 tokens with 50 tokens of overlap, counted with
   `cl100k_base`. Pages are joined into one token stream, so a chunk can span
   pages; each chunk records the page of its first and last token.
5. Embed all chunks with `text-embedding-3-large`, and check there is one
   vector per chunk, all of the same non-zero length.
6. Write: the PDF copy, then the chunks, then the `source` row last.

Steps 1 to 5 run in memory and write nothing. Step 6 is **all-or-nothing**: on
any failure, including Ctrl+C (`except BaseException`), the code removes the
row, the chunks and the PDF copy, in that order, then re-raises. PDF copies are
written to a hidden temp file and moved into place with `os.replace`, so a
crash never leaves a half-written `.pdf`.

`/reindex` first checks that every stored PDF exists and still matches its
sha256, and refuses (naming the files) if not. It then re-ingests every
document into a new collection and calls `Database.swap_index`, one SQLite
transaction that updates the notebook's collection and model and each source's
page counts. If it fails before the swap, the new collection is deleted; if it
is interrupted after the swap committed, the old one is. If the outcome cannot
be determined, both are left to the startup sweep.

## Ask flow

The model finds its own excerpts through one tool, `search_notebook(query)`.
There is no query-rewrite step and no retrieval before the model's first reply.
`Paperbook.ask` is a generator of events (`SearchStarted`, `TextDelta`,
`AnswerSources`, `AnswerDone`).

```mermaid
flowchart TD
    Q[Question from /ask] --> E{Notebook has<br/>any documents?}
    E -- no --> NF0[Reply 'not found in this notebook'<br/>no model call]
    E -- yes --> REQ[Build request: system prompt,<br/>last 3 turns, question]
    REQ --> CALL[Stream a Claude call<br/>tool: search_notebook]
    CALL --> TU{Model asked<br/>to search?}
    TU -- no --> FIN
    TU -- yes --> LIM{Searches used<br/>under 4?}
    LIM -- no --> ERR[Error tool_result:<br/>search limit reached]
    LIM -- yes --> EMB[Embed query, top 5 chunks<br/>from this notebook]
    EMB --> CUT{Best similarity<br/>at least 0.25?}
    CUT -- no --> NONE[Tool result:<br/>no relevant passages]
    CUT -- yes --> NUM[Number chunks S1, S2, ...<br/>in order first seen]
    NUM --> BACK[Send tool_result back]
    NONE --> BACK
    ERR --> BACK
    BACK --> RND{Round 5?}
    RND -- no --> CALL
    RND -- yes --> LAST[Call with tool_choice none:<br/>model must answer]
    LAST --> FIN[Final text]
    FIN --> CHK{stop_reason clean?}
    CHK -- no --> CUT2[AnswerCutOff, nothing saved]
    CHK -- yes --> PARSE[Parse S markers into citations;<br/>flag uncited if none and not 'not found']
    PARSE --> SAVE[Save question and answer<br/>in one SQLite transaction]
    SAVE --> OUT[AnswerSources, AnswerDone]
```

Details checked in `core.py` and `ask.py`:

- The answer model is `claude-sonnet-5-5`. The loop runs up to 5 calls: 4 may
  search (`MAX_SEARCHES`), and the fifth sends `tool_choice: {"type": "none"}`
  while keeping the tool listed, because the history holds `tool_use` blocks.
  A `tool_use` past the limit gets an error result instead of running.
  Unknown tools and blank queries also get error results.
- The model's full reply content (thinking blocks included) is appended to the
  history unchanged, followed by the `tool_result` blocks.
- Retrieval returns the top 5 chunks (`TOP_K`) from the open notebook's own
  collection. Hits whose source row no longer exists are dropped.
- Citation numbers come from `SeenChunks`: a chunk keeps the number it got when
  first seen, across all searches in one answer. Markers outside the seen range
  are ignored.
- Only the last 3 question/answer pairs are sent as history, with markers
  stripped.
- Text from every round is kept, with a blank line between rounds. The
  question and answer are saved together (`insert_exchange`) only when the
  answer is complete. An error, Ctrl+C or closing the generator saves nothing.
- Each ask logs one INFO line: outcome, searches, hits, best similarity,
  citations, duration.

## Fuel iX client

`FuelixLLM` uses the `anthropic` SDK for messages and the `openai` SDK for
embeddings, both with a bearer key. Embeddings go out in batches of at most
128,000 tokens and 2,048 inputs. Retries: up to 3 (`MAX_RETRIES`). Streams
retry only before any text has arrived. Callers only see `FuelixError`.

## Startup sweep and data safety

`Paperbook.open` runs these steps in order, and releases everything if one fails:

1. Create the data folder and open `.lock` with `flock(LOCK_EX | LOCK_NB)`. A
   second instance stops with "already running". Closing the descriptor
   releases the lock, including after a crash.
2. Open SQLite and apply migrations, then open Chroma and the file store.
3. Run `_sweep`, which removes only what no database row points to:
   - Chroma collections named `nb-*` that no notebook row references.
   - Folders under `files/` named as 32-hex ids that no notebook row has.
   - Per notebook: PDFs without a source row, and chunks without a source row.
   - Leftover `.<id>.pdf.tmp` files.
4. The sweep only lists names in the app's own formats (`nb-` prefix,
   32-hex folders, `<id>.pdf`), so other files a user puts under `files/` are
   not touched. Each removal is best-effort: a failure is logged and the sweep
   continues.

Two safeguards:

- **Empty database with orphans.** If the database has no notebooks but
  orphan collections or folders exist, this probably means `paperbook.db` was
  lost or replaced, not that a crash left leftovers. The sweep deletes
  nothing and returns a warning.
- **Missing pieces are reported, not repaired.** A source row whose PDF or
  chunks are missing produces a startup warning naming the file.

Other safety properties: the data folder is created with mode 0700; the lock
file is 0600; the API key is read from the environment or `.env` and is
never logged (per `CLAUDE.md`); `FUELIX_BASE_URL` is only taken from the same
place as the key, so another folder's `.env` cannot redirect it.

## Known limits

- Retrieval is semantic only. `Retriever` is the single seam for adding BM25 or
  hybrid retrieval later; its contract says hits must use the cosine-similarity
  scale or the cutoff has to change.
- Each question costs at least two model calls, even one outside the documents
  (the first call always searches).
- No OCR: scanned PDFs are rejected, and individual empty pages are skipped.
- Page numbers are positions in the PDF, counting from 1, not printed numbers.
- PDF kind is the only `kind` today; the `source.kind` column is constrained to
  `'pdf'` by the schema, so another kind needs a migration.
