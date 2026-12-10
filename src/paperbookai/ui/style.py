"""Colours, the console factory and the protocols the UI depends on."""

import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Protocol, cast
from rich.console import Console
from rich.syntax import ANSISyntaxTheme
from rich.theme import Theme
from paperbookai.models import (
    AddResult,
    AnswerEvent,
    IngestStage,
    Message,
    Notebook,
    ReindexProgress,
    ReindexResult,
    Source,
)

THEME = Theme(
    {
        "marker": "cyan",
        "warn": "yellow",
        "error": "red",
        "prompt": "bold",
        "muted": "dim",
        "markdown.code": "cyan",
        # Rich's Markdown adds colour of its own; "Minimal" keeps cyan for citation markers.
        "markdown.code_block": "none",
        "markdown.block_quote": "none",
        "markdown.list": "none",
        "markdown.item.number": "none",
        "markdown.h2": "underline",
        "markdown.h3": "bold",
        "markdown.h4": "italic",
        "markdown.link": "none",
        "markdown.link_url": "underline",
        "markdown.table.border": "none",
        "markdown.table.header": "bold",
        "markdown.kbd": "bold",
    }
)

# A code theme without colours or a background band, so fenced code reads on any terminal.
# Markdown types `code_theme` as str but hands it to Syntax, which takes a theme object too.
CODE_THEME = cast(str, ANSISyntaxTheme({}))

# C0 and C1 control characters except newline and tab; ESC is how terminals take commands.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def strip_controls(text: str) -> str:
    """Text from the model, a PDF or the user, safe to print: no terminal control codes."""
    return _CONTROLS.sub("", text)

# A choice whose value is SEPARATOR is drawn as a separator line.
SEPARATOR: object = object()


def make_console(**kwargs: Any) -> Console:
    return Console(theme=THEME, **kwargs)


class AnswerStream(Protocol):
    """What the UI needs from `Core.ask`: iterate the events, and close early.

    A generator, such as `Paperbook.ask` returns, fits.
    """

    def __iter__(self) -> Iterator[AnswerEvent]: ...

    def __next__(self) -> AnswerEvent: ...

    def close(self) -> None: ...


class Core(Protocol):
    def list_notebooks(self) -> list[Notebook]: ...

    def create_notebook(self, name: str) -> Notebook: ...

    def delete_notebook(self, notebook_id: str) -> None: ...

    def list_sources(self, notebook_id: str) -> list[Source]: ...

    def remove_source(self, source_id: str) -> None: ...

    def add_pdf(
        self,
        notebook_id: str,
        path: Path,
        progress: Callable[[IngestStage], None] | None = None,
    ) -> AddResult: ...

    def reindex(
        self,
        notebook_id: str,
        progress: Callable[[ReindexProgress], None] | None = None,
    ) -> ReindexResult: ...

    def list_messages(self, notebook_id: str) -> list[Message]: ...

    def ask(self, notebook_id: str, question: str) -> AnswerStream: ...


class Prompts(Protocol):
    def select(self, message: str, choices: list[tuple[str, object]]) -> object | None: ...

    def text(self, message: str) -> str | None: ...

    def confirm(self, message: str) -> bool: ...
