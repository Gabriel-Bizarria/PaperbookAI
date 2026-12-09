# PaperbookAI

A local CLI where you keep notebooks, attach PDFs to them, and ask questions answered only from those documents, with file and page citations.

## Usage

Run `uv run paperbookai` in a terminal. Pick or create a notebook, add PDFs with `/add <path>`, and ask questions with `/ask <question>`; `/help` lists the commands. Install the command with `uv tool install .`.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if needed.

```bash
uv sync
```

## Configuration

Create a `.env` file in the folder you run PaperbookAI from, or in the data folder:

```dotenv
FUELIX_API_KEY=
FUELIX_BASE_URL=https://api.fuelix.ai

# PAPERBOOKAI_DATA_DIR=~/.paperbookai
# PAPERBOOKAI_LOG_LEVEL=INFO
```

Only `FUELIX_API_KEY` is required. Real environment variables take priority over `./.env`, which takes priority over the data folder's `.env`.
