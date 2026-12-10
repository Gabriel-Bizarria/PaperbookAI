# PaperbookAI

PaperbookAI is a study project: a small local CLI that I built to learn, and to show, how retrieval-augmented generation works end to end. You keep notebooks, attach PDFs to them, and ask questions that are answered only from that notebook's documents, with file and page citations. Everything runs in one Python process, with no server and no authentication. The design choices were measured with evaluations rather than guessed, and the write-ups are linked below.

## What this demonstrates

- **Retrieval-augmented generation (RAG):** PDFs are split into chunks, embedded with `text-embedding-3-large`, stored in one ChromaDB collection per notebook, and retrieved by cosine similarity with a not-found cutoff. See [docs/rag-and-chunking.md](docs/rag-and-chunking.md).
- **An agentic tool loop:** Claude decides what to look up. It calls one tool, `search_notebook`, up to 4 times per question, and answers only from what comes back. See [docs/agentic-loop.md](docs/agentic-loop.md).
- **Chunking evaluation:** 350-token chunks with 50-token overlap were chosen against a 500-token alternative using a top-5 hit-rate baseline on expected pages. See [docs/rag-and-chunking.md](docs/rag-and-chunking.md).
- **Prompt evaluation:** the system prompts are tested for staying grounded, citing pages and saying "not found" when context is missing. See [docs/prompt-evaluation.html](docs/prompt-evaluation.html).
- **Model-graded evals:** end-to-end answers are graded by `claude-opus-5-5` against a reference answer and the expected page. See [docs/prompt-evaluation.html](docs/prompt-evaluation.html) and [docs/decisions.md](docs/decisions.md).

How the pieces fit together is in [docs/architecture.md](docs/architecture.md), and what the project deliberately does not do is in [docs/limitations.md](docs/limitations.md).

# The idea behind this project

The idea was to study how to apply certain approaches to create a simple system with LLMs, understanding each one of the techniques, evaluating them and taking decisions about it, in order to improve the output quality and overall performance. The project should be simple and straight to the point.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync
```

Create a `.env` file in the folder you run PaperbookAI from (see [Configuration](#configuration)) with your `FUELIX_API_KEY`, then run:

```bash
uv run paperbookai
```

Pick or create a notebook, add PDFs with `/add <path>`, and ask questions with `/ask <question>`; `/help` lists the commands. To install the command instead, use `uv tool install .`. It needs an interactive terminal.

## Example session

This is an illustration of the flow, written by hand. It is not captured output, and the file names, pages and wording are made up.

```text
> /add ~/papers/example-paper.pdf
Added example-paper.pdf

> /ask What method does the paper use to evaluate its results?
  searching: evaluation method
The paper evaluates its results with <method described in the document> [S1].
It also compares against <baseline described in the document> [S2].

Sources
  [S1] example-paper.pdf, p. <n>
  [S2] example-paper.pdf, p. <n>

> /ask Who won the most recent football world cup?
Not found in this notebook.
```

## Commands

| Command | Does |
| --- | --- |
| `/ask <question>` | Asks a question about the notebook's documents (text without a leading `/` is not sent) |
| `/add <path>` | Adds a PDF |
| `/docs` | Lists documents with page counts and skipped pages |
| `/remove <document>` | Removes a document, after a confirmation |
| `/reindex` | Re-embeds all the notebook's documents |
| `/back` | Returns to the notebook list |
| `/help` | Lists the commands |

Ctrl+C stops an answer without saving it. Ctrl+D leaves the chat.

## How answers are made

Claude searches the open notebook (up to 4 searches per question), answers only from what it finds and cites each claim as `[S1]`, `[S2]`… with file and page. If the documents do not contain the answer, it says "not found in this notebook". An answer that cites nothing is flagged.

Each question costs at least two `claude-sonnet-5-5` calls, plus one embedding call per search.

## What leaves your machine

Fuel iX (`https://api.fuelix.ai`) is the only remote service. It receives the text of your PDF chunks (to embed them, and as context for answers), your questions, the search queries Claude writes, the last 3 chat turns and the prompts. PDFs, the database and the vectors stay in the data folder (`~/.paperbookai` by default). There is no OCR: pages without text are skipped.

## Configuration

Create a `.env` file in the folder you run PaperbookAI from, or in the data folder:

```dotenv
FUELIX_API_KEY=YOUR_APP_KEY
FUELIX_BASE_URL=https://api.fuelix.ai

# PAPERBOOKAI_DATA_DIR=~/.paperbookai
# PAPERBOOKAI_LOG_LEVEL=INFO
```

Only `FUELIX_API_KEY` is required. Real environment variables take priority over `./.env`, which takes priority over the data folder's `.env`.

`PAPERBOOKAI_LOG_LEVEL` is one of `DEBUG`, `INFO`, `WARNING` or `ERROR`. Logs go to `<data>/logs/app.log`. At `INFO` they hold no questions, answers or document text; at `DEBUG` they do (prompts, chunks and answers), so keep `DEBUG` for troubleshooting. The API key is never logged.

## Documentation

- [docs/architecture.md](docs/architecture.md): layers, modules, storage and the Fuel iX client.
- [docs/rag-and-chunking.md](docs/rag-and-chunking.md): ingest, chunking, embeddings, retrieval and the chunking evaluation.
- [docs/agentic-loop.md](docs/agentic-loop.md): the `search_notebook` tool, the bounded search loop and citations.
- [docs/prompt-evaluation.html](docs/prompt-evaluation.html): prompt evaluation and model-graded evals.
- [docs/decisions.md](docs/decisions.md): the design decisions and the reasons behind them.
- [docs/limitations.md](docs/limitations.md): known limits and what is out of scope.

## Licence

No licence has been chosen yet. PaperbookAI depends on PyMuPDF, which is AGPL-licensed; settle that before sharing or distributing the tool.

## Demo

Small demo showing the core feature of the app

https://github.com/user-attachments/assets/852eede3-e8d4-432e-b52f-01da6bf0fd91
