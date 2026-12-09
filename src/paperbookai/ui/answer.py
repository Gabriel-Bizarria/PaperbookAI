import re
from collections.abc import Sequence
from rich.console import Console, ConsoleOptions, RenderResult
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import Segment
from rich.spinner import Spinner
from rich.text import Text
from paperbookai.ask import is_not_found
from paperbookai.errors import PaperbookError
from paperbookai.models import (
    HISTORY_TURNS,
    AnswerSources,
    Citation,
    Message,
    SearchStarted,
    TextDelta,
)
from paperbookai.ui.style import CODE_THEME, Core, strip_controls

"""Streaming an answer, printing a finished one with its sources, and saved chat history."""

# A run of marker groups, such as [S1][S2] or [S1, S3]; one code span holds the whole run
# (a backtick between two adjacent spans would join them into a single span).
_MARKERS = re.compile(r"(?:\[\s*S\s*\d+(?:\s*,\s*S\s*\d+)*\s*\])+", re.IGNORECASE)


def format_pages(c: Citation) -> str:
    if c.page_start == c.page_end:
        return f"p. {c.page_start}"
    return f"p. {c.page_start}–{c.page_end}"


def print_sources(console: Console, citations: Sequence[Citation]) -> None:
    console.print(Text("  Sources", style="muted"))
    for c in citations:
        line = Text("  ")
        line.append(f"[S{c.number}]", style="marker")
        line.append(f" {strip_controls(c.filename)} {format_pages(c)}", style="muted")
        console.print(line)


def _markdown(text: str) -> Markdown:
    text = _MARKERS.sub(lambda m: f"`{m.group(0)}`", strip_controls(text))
    return Markdown(text, code_theme=CODE_THEME)


def print_answer(console: Console, text: str, citations: Sequence[Citation]) -> None:
    if not citations and is_not_found(text):
        console.print(Text(strip_controls(text).strip(), style="muted"))
        return
    
    console.print(_markdown(text))

    if citations:
        print_sources(console, citations)


def print_history(
    console: Console, messages: Sequence[Message], turns: int = HISTORY_TURNS
) -> None:
    exchanges: list[tuple[Message, Message]] = []
    pending: Message | None = None

    for m in messages:
        if m.role == "user":
            pending = m
        elif m.role == "assistant" and pending is not None:
            exchanges.append((pending, m))
            pending = None
    for i, (question, answer) in enumerate(exchanges[-turns:]):
        if i:
            console.print()
        line = Text()
        line.append("› ", style="prompt")
        line.append(strip_controls(question.text), style="prompt")
        console.print(line)
        print_answer(console, answer.text, answer.citations or ())


class _LiveAnswer:
    """The answer so far as Markdown, cut to its last lines so it fits the window.

    Staying shorter than the window lets the transient Live erase every line it drew,
    so nothing it showed is left behind in the scrollback.
    """

    def __init__(self) -> None:
        self.text = ""
        self._waiting = Spinner("dots", Text("Thinking…", style="muted"), style="muted")

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        if not self.text:
            yield self._waiting
            return
        lines = console.render_lines(_markdown(self.text), options, pad=False)
        keep = max(1, options.size.height - 1)
        for i, line in enumerate(lines[-keep:]):
            if i:
                yield Segment.line()
            yield from line


def _status(console: Console, text: str, style: str) -> None:
    console.print(Text(strip_controls(text), style=style))


def _message_count(core: Core, notebook_id: str, default: int) -> int:
    try:
        return len(core.list_messages(notebook_id))
    except PaperbookError:
        return default


def stream_answer(console: Console, core: Core, notebook_id: str, question: str) -> None:
    """Show the answer live while it streams, then print it once with its sources.

    Ctrl+C and core errors are reported on the console; neither PaperbookError nor
    KeyboardInterrupt escapes.
    """
    try:
        before = len(core.list_messages(notebook_id))
        answer = core.ask(notebook_id, question)
    except PaperbookError as exc:
        _status(console, str(exc), "error")
        return
    
    view = _LiveAnswer()
    citations: tuple[Citation, ...] = ()
    uncited = False

    try:
        with Live(
            view,
            console=console,
            transient=True,
            refresh_per_second=10,
            vertical_overflow="visible",
        ):
            for event in answer:
                if isinstance(event, TextDelta):
                    view.text += event.text
                elif isinstance(event, SearchStarted):
                    # Printed through the Live, so the line stays above the answer.
                    _status(console, f"  Searching: {event.query}", "muted")
                elif isinstance(event, AnswerSources):
                    citations = event.citations
                    uncited = event.uncited
    except KeyboardInterrupt:
        answer.close()
        if view.text:
            print_answer(console, view.text, ())
        if _message_count(core, notebook_id, before) > before:
            _status(console, "Stopped; the answer was already saved.", "muted")
        else:
            _status(console, "Stopped, not saved.", "muted")
        return
    except PaperbookError as exc:
        answer.close()
        if not view.text:
            _status(console, str(exc), "error")
            return
        print_answer(console, view.text, ())
        _status(console, str(exc), "error")
        if _message_count(core, notebook_id, before) == before:
            _status(console, "Not saved.", "muted")
        return
    print_answer(console, view.text, citations)
    if uncited:
        _status(console, "This answer cites no sources from the notebook.", "warn")
