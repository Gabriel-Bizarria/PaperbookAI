"""Colours, the console factory and the protocols the UI depends on."""

import re
from typing import Any, Protocol

from rich.console import Console
from rich.theme import Theme

from paperbookai.models import Notebook, Source

THEME = Theme(
    {
        "marker": "cyan",
        "warn": "yellow",
        "error": "red",
        "muted": "dim",
    }
)

# C0 and C1 control characters except newline and tab; ESC is how terminals take commands.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def strip_controls(text: str) -> str:
    """Text from the model, a PDF or the user, safe to print: no terminal control codes."""
    return _CONTROLS.sub("", text)

# A choice whose value is SEPARATOR is drawn as a separator line.
SEPARATOR: object = object()


def make_console(**kwargs: Any) -> Console:
    return Console(theme=THEME, **kwargs)


class Core(Protocol):
    def list_notebooks(self) -> list[Notebook]: ...

    def create_notebook(self, name: str) -> Notebook: ...

    def delete_notebook(self, notebook_id: str) -> None: ...

    def list_sources(self, notebook_id: str) -> list[Source]: ...


class Prompts(Protocol):
    def select(self, message: str, choices: list[tuple[str, object]]) -> object | None: ...

    def text(self, message: str) -> str | None: ...

    def confirm(self, message: str) -> bool: ...
