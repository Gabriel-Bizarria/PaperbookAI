# PaperbookAI

A local CLI where you keep notebooks, attach PDFs to them, and ask questions answered only from those documents, with file and page citations.

## Usage

Run `uv run paperbookai` in a terminal. Pick or create a notebook, add PDFs with `/add <path>`, and ask questions with `/ask <question>`; `/help` lists the commands. Install the command with `uv tool install .`.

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

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync
```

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

## Licence

No licence has been chosen yet. PaperbookAI depends on PyMuPDF, which is AGPL-licensed; settle that before sharing or distributing the tool.
