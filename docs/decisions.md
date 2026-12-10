# Decision log

Short record of the main design choices in PaperbookAI: what was decided, what else was considered, why, and where it stands. Details live in `CLAUDE.md`; this file only keeps the reasoning.

Status words: **In place** (built and covered by tests), **In place, partly verified** (built; a part is only checked against a fake), **Open** (not settled).

## 1. Bundle the cl100k_base tokenizer

- **Decision:** Ship `cl100k_base.tiktoken` inside the package (`src/paperbookai/data/`). `tokens.py` builds the encoding from it after checking its SHA-256, and never calls `tiktoken.get_encoding`.
- **Alternatives:** let `tiktoken` download and cache the file on first use; count characters or words instead of tokens.
- **Reason:** `cl100k_base` is the encoding used by `text-embedding-3-large`, so chunk sizes (350 tokens, 50 overlap) are counted the way the embedding model counts them. A download would need the network on first run and would trust whatever is fetched; the bundled file works offline and a wrong or corrupted file is refused with a clear error.
- **Status:** In place. Licence of the file is not yet checked (see limitations).

## 2. SQLite is the source of truth; deletes remove the row first

- **Decision:** Notebooks, sources and chat live in SQLite. Deleting a notebook or document removes the row first, then the vectors and the PDF copy. A failed cleanup after that is logged at WARNING and left to the startup sweep.
- **Alternatives:** delete vectors and files first; keep all state in Chroma metadata; two-phase "marked for deletion" flag.
- **Reason:** One store has to decide what exists. With the row gone first, a crash leaves harmless orphans (invisible to the user, removable later) and never a visible document with missing data. The other order could leave a listed document whose chunks are gone.
- **Status:** In place.

## 3. One Chroma collection per notebook, cosine distance

- **Decision:** Each notebook gets its own ChromaDB collection, created with `hnsw: {space: cosine}`.
- **Alternatives:** one shared collection filtered by notebook id; Chroma's default distance (squared L2).
- **Reason:** Separate collections make isolation structural: a query cannot return another notebook's chunks, and deleting a notebook is dropping one collection. Cosine gives a similarity on a known scale, which the not-found cutoff (0.25) needs.
- **Status:** In place.

## 4. All-or-nothing ingest

- **Decision:** `/add` does extraction, chunking and embedding in memory, then writes the PDF copy, the chunks and finally the `source` row. Any failure, Ctrl+C included, removes the row, chunks and copy.
- **Alternatives:** write incrementally and resume later; write the row first.
- **Reason:** A half-indexed document would answer questions from part of its content without saying so. Writing the row last means a document is listed only when it is complete.
- **Status:** In place.

## 5. Semantic-only retrieval behind one interface

- **Decision:** Retrieval is embedding search only, behind the `Retriever` protocol in `retrieval.py`. No BM25 or hybrid in v1.
- **Alternatives:** BM25 only; hybrid with rank fusion.
- **Reason:** Keeps v1 small and lets the evaluation show whether keyword search is needed. The interface means a second retriever can be added without touching the rest, with one caveat: hits must carry a cosine-scale `similarity`, because the not-found cutoff compares against it.
- **Status:** In place. Hybrid search is deferred, not rejected.

## 6. Pin exact model names

- **Decision:** `text-embedding-3-large`, `claude-sonnet-5-5` and (for the grader) `claude-opus-5-5`, never aliases. The embedding model is stored per notebook.
- **Alternatives:** aliases such as `claude-sonnet`; one global model setting.
- **Reason:** An alias can change behaviour under the same name, which would silently move evaluation scores and prompt behaviour. Vectors only make sense with the model that produced them, so changing it requires `/reindex`.
- **Status:** In place.

## 7. Only the core library touches storage and the network

- **Decision:** CLI → core → (storage, Fuel iX). The UI layer talks to `Paperbook` in `core.py` and nothing else.
- **Alternatives:** let commands call the database or the client directly.
- **Reason:** One place to enforce isolation, the all-or-nothing rules and what is sent to the API. It also lets CLI tests run against a fake core, and gives a clean seam for a later port.
- **Status:** In place.

## 8. Startup sweep that refuses to delete when the database has no notebooks

- **Decision:** At startup the core removes collections, PDF folders and temp files that no database row points to, limited to names in the app's own formats. If the database has no notebooks but such leftovers exist, it deletes nothing and warns.
- **Alternatives:** never sweep; sweep always; require a manual command.
- **Reason:** Cleanup after failed deletes is needed (decision 2). But an empty database next to existing collections most likely means a lost or replaced `paperbook.db`; deleting then would destroy data that a restored database still needs. Refusing costs a warning; deleting could cost the user's index.
- **Status:** In place. It has a known gap (see limitations).

## 9. Hide SDK environment variables while building clients

- **Decision:** `llm.py` removes every `ANTHROPIC_*` and `OPENAI_*` variable from `os.environ` while the two SDK clients are built, then restores them.
- **Alternatives:** trust the environment; patch each SDK option individually.
- **Reason:** The SDKs read such variables for the key, host and headers. A stray `OPENAI_BASE_URL` could send the Fuel iX key to another host. The same idea applies to `FUELIX_BASE_URL`, which is only read from the same place as `FUELIX_API_KEY`.
- **Trade-off:** It briefly changes process-wide state, so it assumes single-threaded use (noted in the code).
- **Status:** In place.

## 10. Agentic search loop instead of fixed retrieval

- **Decision:** The model gets one tool, `search_notebook(query)`, and may search up to 4 times per question. After 4 rounds the next call is sent with `tool_choice: {"type": "none"}`. Before this, the app rewrote the question and retrieved once.
- **Alternatives:** fixed pipeline (rewrite, retrieve top 5, answer) with the `ANSWER_SYSTEM` prompt.
- **Reason:** Multi-part questions need several searches, and the model can pick its own queries. Cost: at least two Sonnet calls per question, even for out-of-scope ones. Measured evidence is thin: on 10 hard cases (one run, graded by Opus) scores were within noise of the older prompt, so the claimed gain is flexibility, not a proven score improvement.
- **Status:** In place.
