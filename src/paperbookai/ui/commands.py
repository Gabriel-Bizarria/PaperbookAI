"""The slash commands of the chat prompt and the dispatcher for a typed line."""

import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.text import Text
from paperbookai.errors import PaperbookError
from paperbookai.models import IngestStage, Notebook, ReindexProgress, Source
from paperbookai.ui.answer import stream_answer
from paperbookai.ui.style import Core, Prompts, strip_controls

class CommandError(Exception):
    """A user mistake in a command; the message is shown in red."""


@dataclass
class ChatContext:
    core: Core
    prompts: Prompts
    console: Console
    notebook: Notebook


COMMANDS: dict[str, str] = {
    "/ask <question>": "Ask a question about this notebook's documents",
    "/add <path>": "Add a PDF to this notebook",
    "/docs": "List the documents",
    "/remove <document>": "Remove a document (its number from /docs or its filename)",
    "/reindex": "Re-embed all documents",
    "/back": "Back to the notebook list",
    "/help": "Show this list",
}


def _say(console: Console, text: str, style: str | None = None) -> None:
    console.print(Text(strip_controls(text), style=style or ""))


def parse_path(arg: str) -> Path:
    """The path typed after /add: quotes and backslash escapes are honoured.

    A line shlex cannot read (an unbalanced quote, as in O'Brien.pdf) is taken literally.
    """
    arg = arg.strip()

    try:
        parts = shlex.split(arg)
    except ValueError:
        parts = [arg]
    if not any(parts):
        raise ValueError("empty path")
    return Path(" ".join(parts)).expanduser()


def _unquote(arg: str) -> str:
    """Strip one pair of matching quotes around the whole argument."""
    arg = arg.strip()

    if len(arg) >= 2 and arg[0] == arg[-1] and arg[0] in "\"'":
        return arg[1:-1].strip()
    return arg


def resolve_document(sources: Sequence[Source], arg: str) -> Source:
    arg = _unquote(arg)

    if not arg:
        raise CommandError("Usage: /remove <number or filename>")
    
    if arg.isdecimal():
        index = int(arg)
        if 1 <= index <= len(sources):
            return sources[index - 1]
        raise CommandError(f"No document {arg} in this notebook. /docs lists them.")
    matches = [s for s in sources if s.filename.casefold() == arg.casefold()]

    if not matches:
        raise CommandError(f"No document {arg} in this notebook. /docs lists them.")
    
    if len(matches) > 1:
        raise CommandError(
            f"More than one document is named {matches[0].filename}; use its number from /docs."
        )
    return matches[0]


def _pages_text(pages: Sequence[int]) -> str:
    return ", ".join(str(p) for p in pages)


def _skipped_line(pages: Sequence[int]) -> str:
    noun = "page" if len(pages) == 1 else "pages"
    return f"Skipped {noun} {_pages_text(pages)} (no text)"


def cmd_add(ctx: ChatContext, arg: str) -> None:
    console = ctx.console

    if not arg.strip():
        _say(console, "Usage: /add <path to a PDF>")
        return
    
    try:
        path = parse_path(arg)
    except ValueError:
        _say(console, "Usage: /add <path to a PDF>")
        return
    
    if not path.is_file():
        _say(console, f"File not found: {path}", "error")
        return
    
    try:
        name = strip_controls(path.name)
        with console.status(Text(f"Reading {name}…")) as status:

            def progress(stage: IngestStage) -> None:
                status.update(Text(f"{stage.value.capitalize()} {name}…"))

            result = ctx.core.add_pdf(ctx.notebook.id, path, progress)
    except KeyboardInterrupt:
        _say(console, "Stopped; nothing was added.", "muted")
        return
    except PaperbookError as exc:
        _say(console, str(exc), "error")
        return
    
    pages = result.source.pages

    _say(
        console,
        f"✓ Added {result.source.filename} ({pages} {'page' if pages == 1 else 'pages'})",
        "muted",
    )

    if result.skipped_pages:
        _say(console, f"! {_skipped_line(result.skipped_pages)}", "warn")


def cmd_docs(ctx: ChatContext) -> None:
    try:
        sources = ctx.core.list_sources(ctx.notebook.id)
    except PaperbookError as exc:
        _say(ctx.console, str(exc), "error")
        return
    
    if not sources:
        _say(ctx.console, "No documents yet.", "muted")
        return
    
    table = Table(box=None, header_style="muted", pad_edge=False)

    table.add_column("#", justify="right")
    table.add_column("File", overflow="fold")
    table.add_column("Pages", justify="right")
    table.add_column("Skipped")
    table.add_column("Added")

    for i, s in enumerate(sources, 1):
        table.add_row(
            Text(str(i)),
            Text(strip_controls(s.filename)),
            Text(str(s.pages)),
            Text(_pages_text(s.skipped_pages) if s.skipped_pages else "—"),
            Text(str(datetime.fromisoformat(s.created_at).astimezone().date())),
        )
    ctx.console.print(table)


def cmd_remove(ctx: ChatContext, arg: str) -> None:
    console = ctx.console

    if not arg.strip():
        _say(console, "Usage: /remove <number or filename>")
        return
    
    try:
        source = resolve_document(ctx.core.list_sources(ctx.notebook.id), arg)
        if not ctx.prompts.confirm(f"Remove {source.filename} and its chunks?"):
            return
        ctx.core.remove_source(source.id)
    except (PaperbookError, CommandError) as exc:
        _say(console, str(exc), "error")
        return
    
    _say(console, f"✓ Removed {source.filename}", "muted")


def cmd_reindex(ctx: ChatContext) -> None:
    console = ctx.console

    try:
        with console.status(Text("Reindexing…")) as status:

            def progress(step: ReindexProgress) -> None:
                status.update(Text(f"Reindexing {step.done}/{step.total} {step.filename}"))

            result = ctx.core.reindex(ctx.notebook.id, progress)
    except KeyboardInterrupt:
        _say(console, "Stopped; the old index is kept.", "muted")
        return
    
    except PaperbookError as exc:
        _say(console, str(exc), "error")
        return
    
    _say(console, f"✓ Reindexed {result.sources} documents ({result.chunks} chunks)", "muted")

    # The index is already swapped in: a failed or interrupted lookup only costs the names.
    names: dict[str, str] = {}

    if result.skipped_pages:
        try:
            names = {s.id: s.filename for s in ctx.core.list_sources(ctx.notebook.id)}
        except (PaperbookError, KeyboardInterrupt):
            pass
    
    for source_id, pages in result.skipped_pages.items():
        noun = "page" if len(pages) == 1 else "pages"
        name = names.get(source_id, source_id)
        _say(console, f"! {name}: skipped {noun} {_pages_text(pages)} (no text)", "warn")


def cmd_ask(ctx: ChatContext, arg: str) -> None:
    question = arg.strip()

    if not question:
        _say(ctx.console, "Usage: /ask <question>")
        return
    stream_answer(ctx.console, ctx.core, ctx.notebook.id, question)


def cmd_help(ctx: ChatContext) -> None:
    width = max(len(usage) for usage in COMMANDS)

    for usage, text in COMMANDS.items():
        line = Text("  ")
        line.append(usage.ljust(width), style="bold")
        line.append(f"  {text}")
        ctx.console.print(line)
    _say(ctx.console, "Text without a leading / is not sent anywhere; start a question with /ask.", "muted")


def handle_line(ctx: ChatContext, line: str) -> bool:
    """Run one typed line. Returns False for /back, True otherwise."""
    line = line.strip()

    if not line:
        return True
    if not line.startswith("/"):
        _say(ctx.console, "Start a question with /ask. /help lists commands.", "muted")
        return True
    
    name, _, arg = line.partition(" ")
    
    if name == "/back":
        return False
    if name == "/ask":
        cmd_ask(ctx, arg)
    elif name == "/add":
        cmd_add(ctx, arg)
    elif name == "/docs":
        cmd_docs(ctx)
    elif name == "/remove":
        cmd_remove(ctx, arg)
    elif name == "/reindex":
        cmd_reindex(ctx)
    elif name == "/help":
        cmd_help(ctx)
    else:
        _say(ctx.console, f"Unknown command {name}. /help lists them.", "error")
    return True
