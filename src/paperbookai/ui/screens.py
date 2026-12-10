"""The notebook picker, the chat loop and the real prompts they run on."""

import logging
from collections.abc import Callable, Iterable
from typing import Any
import questionary
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent, Completer, Completion, PathCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent, merge_key_bindings
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text
from paperbookai.errors import PaperbookError
from paperbookai.models import Notebook
from paperbookai.ui.answer import print_history
from paperbookai.ui.commands import COMMANDS, ChatContext, handle_line
from paperbookai.ui.style import SEPARATOR, Core, Prompts, strip_controls

log = logging.getLogger(__name__)

# The values of the picker's fixed entries.
NEW: object = object()
DELETE: object = object()
QUIT: object = object()

LineReader = Callable[[], str]
"""Returns a typed line; raises EOFError on Ctrl+D and KeyboardInterrupt on Ctrl+C."""

HINT = "Add a PDF with /add <path>. /help lists commands."

PLACEHOLDER = "Type /ask to make a question, /add to insert a new PDF or /help to know more commands"
"""Shown dimmed in the chat prompt until something is typed."""

# "Minimal" colours for questionary: the terminal's own text colour, bold and dim.
_STYLE = questionary.Style(
    [
        ("qmark", "bold"),
        ("question", "bold"),
        ("pointer", "bold"),
        ("highlighted", "bold"),
        ("selected", ""),
        ("separator", "fg:ansibrightblack"),
        ("instruction", "fg:ansibrightblack"),
        ("answer", "fg:ansibrightblack"),
        ("text", ""),
        ("disabled", "fg:ansibrightblack italic"),
    ]
)


def _ask(question: questionary.Question) -> Any:
    """`unsafe_ask` with Ctrl+D raising EOFError in every dialog.

    questionary's select has no Ctrl+D binding (its catch-all handler swallows the key),
    and text uses Ctrl+D as delete-forward once something is typed.
    """
    ctrl_d = KeyBindings()

    @ctrl_d.add("c-d")
    def _(event: KeyPressEvent) -> None:
        event.app.exit(exception=EOFError())

    app = question.application
    app.key_bindings = (
        merge_key_bindings([app.key_bindings, ctrl_d]) if app.key_bindings else ctrl_d
    )
    return question.unsafe_ask()


class QuestionaryPrompts:
    """`Prompts` on questionary. Ctrl+C or Ctrl+D cancels: `None`, or `False` for confirm.

    Keyword arguments (such as prompt_toolkit `input` and `output`) go to every prompt.
    """

    def __init__(self, **kwargs: Any) -> None:
        self._kwargs = kwargs

    def select(self, message: str, choices: list[tuple[str, object]]) -> object | None:
        # Choices carry their index: questionary would turn a value of None into the title.
        items: list[questionary.Choice | questionary.Separator] = [
            questionary.Separator("─" * 14)
            if value is SEPARATOR
            else questionary.Choice(title, value=i)
            for i, (title, value) in enumerate(choices)
        ]
        try:
            index = _ask(
                questionary.select(
                    message, choices=items, pointer="❯", style=_STYLE, **self._kwargs
                )
            )
        except (KeyboardInterrupt, EOFError):
            return None
        if not isinstance(index, int):
            return None
        return choices[index][1]

    def text(self, message: str) -> str | None:
        try:
            answer = _ask(questionary.text(message, style=_STYLE, **self._kwargs))
        except (KeyboardInterrupt, EOFError):
            return None
        return answer if isinstance(answer, str) else None

    def confirm(self, message: str) -> bool:
        try:
            answer = _ask(
                questionary.confirm(message, default=False, style=_STYLE, **self._kwargs)
            )
        except (KeyboardInterrupt, EOFError):
            return False
        return answer is True


class _ChatCompleter(Completer):
    """Command names after `/`, file paths after `/add `."""

    def __init__(self) -> None:
        self._names = [usage.split()[0] for usage in COMMANDS]
        self._paths = PathCompleter(expanduser=True)

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor
        if text.startswith("/add "):
            path = text[len("/add ") :].lstrip()
            yield from self._paths.get_completions(Document(path, len(path)), complete_event)
        elif text.startswith("/") and " " not in text:
            for name in self._names:
                if name.startswith(text):
                    yield Completion(name, start_position=-len(text))


def make_line_reader() -> LineReader:
    session: PromptSession[str] = PromptSession(
        completer=_ChatCompleter(),
        placeholder=FormattedText([("fg:ansibrightblack", PLACEHOLDER)]),
    )
    message = FormattedText([("bold", "› ")])
    return lambda: session.prompt(message)


def _say(console: Console, text: str, style: str | None = None) -> None:
    console.print(Text(strip_controls(text), style=style or ""))


def _header(console: Console, name: str) -> None:
    line = Text("── ", style="muted")
    line.append(strip_controls(name))
    line.append(" ")
    line.append("─" * max(3, console.width - cell_len(line.plain)))
    console.print(line, no_wrap=True, overflow="crop")


def chat_loop(ctx: ChatContext, read_line: LineReader) -> None:
    console = ctx.console
    _header(console, ctx.notebook.name)
    console.print()

    try:
        print_history(console, ctx.core.list_messages(ctx.notebook.id))
        
        if not ctx.core.list_sources(ctx.notebook.id):
            _say(console, HINT, "muted")
    except PaperbookError as exc:
        _say(console, str(exc), "error")
    while True:
        try:
            line = read_line()
        except KeyboardInterrupt:
            continue
        except EOFError:
            return
        
        try:
            if not handle_line(ctx, line):
                return
        except KeyboardInterrupt:
            pass
        except Exception as exc:  # a bug or a failing disk: keep the chat usable
            log.error("Unexpected error in a command: %s: %s", type(exc).__name__, exc)
            log.debug("Traceback", exc_info=True)
            _say(
                console,
                f"Something went wrong ({type(exc).__name__}). See the log for details.",
                "error",
            )

        if line.strip():
            console.print()


def _doc_count(n: int) -> str:
    return "1 doc" if n == 1 else f"{n} docs"


def _picker_choices(core: Core) -> list[tuple[str, object]]:
    notebooks = core.list_notebooks()
    counts = [len(core.list_sources(nb.id)) for nb in notebooks]
    width = max((cell_len(nb.name) for nb in notebooks), default=0)

    choices: list[tuple[str, object]] = [
        (nb.name + " " * (width - cell_len(nb.name) + 2) + _doc_count(n), nb)
        for nb, n in zip(notebooks, counts, strict=True)
    ]

    if notebooks:
        choices.append(("", SEPARATOR))

    choices.append(("+ New notebook", NEW))

    if notebooks:
        choices.append(("− Delete a notebook", DELETE))

    choices.append(("Quit", QUIT))
    return choices


def _create(core: Core, prompts: Prompts, console: Console) -> Notebook | None:
    name = prompts.text("Notebook name")

    if name is None or not name.strip():
        return None
    
    try:
        return core.create_notebook(name)
    except PaperbookError as exc:
        _say(console, str(exc), "error")
        return None


def _delete(core: Core, prompts: Prompts, console: Console) -> None:
    choices: list[tuple[str, object]] = [(nb.name, nb) for nb in core.list_notebooks()]
    choices.append(("Cancel", None))
    nb = prompts.select("Delete which notebook?", choices)

    if not isinstance(nb, Notebook):
        return
    if not prompts.confirm(f"Delete {nb.name} and all its documents and chat?"):
        return
    
    try:
        core.delete_notebook(nb.id)
    except PaperbookError as exc:
        _say(console, str(exc), "error")


def picker_loop(
    core: Core, prompts: Prompts, console: Console, open_chat: Callable[[Notebook], None]
) -> None:
    """Pick, create or delete notebooks until Quit (or a cancelled picker)."""
    while True:
        choice = prompts.select("Pick a notebook", _picker_choices(core))

        if choice is None or choice is QUIT:
            return
        
        if choice is NEW:
            nb = _create(core, prompts, console)
            if nb is not None:
                open_chat(nb)
        elif choice is DELETE:
            _delete(core, prompts, console)
        elif isinstance(choice, Notebook):
            open_chat(choice)


def interactive(core: Core, console: Console) -> None:
    prompts = QuestionaryPrompts()
    picker_loop(
        core,
        prompts,
        console,
        open_chat=lambda nb: chat_loop(ChatContext(core, prompts, console, nb), make_line_reader()),
    )
