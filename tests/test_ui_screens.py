import pytest
from fake_core import FakeCore, ScriptedPrompts, make_notebook, make_source
from paperbookai.errors import DuplicateNotebookName
from paperbookai.models import Message
from paperbookai.ui.commands import ChatContext
from paperbookai.ui.screens import (
    DELETE,
    NEW,
    QUIT,
    QuestionaryPrompts,
    chat_loop,
    picker_loop,
)
from paperbookai.ui.style import SEPARATOR, make_console


def _console():
    return make_console(record=True, width=80)


def _run_picker(core, prompts):
    console = _console()
    opened = []
    picker_loop(core, prompts, console, opened.append)
    return opened, console.export_text()


def _picker_choices(prompts, i=0):
    kind, message, choices = prompts.asked[i]
    assert (kind, message) == ("select", "Pick a notebook")
    return choices


def test_picker_opens_notebook():
    nb = make_notebook("Physics")
    core = FakeCore([nb])
    prompts = ScriptedPrompts(select=[nb, None])
    opened, _ = _run_picker(core, prompts)
    assert opened == [nb]
    assert [kind for kind, *_ in prompts.asked] == ["select", "select"]


def test_picker_lists_counts_and_literal_names():
    a, b = make_notebook("[red]x"), make_notebook("B")
    sources = {
        a.id: [make_source(a.id, "a.pdf")],
        b.id: [make_source(b.id, "b.pdf"), make_source(b.id, "c.pdf")],
    }
    prompts = ScriptedPrompts(select=[None])
    _run_picker(FakeCore([a, b], sources), prompts)
    choices = _picker_choices(prompts)
    titles = {value: title for title, value in choices}
    assert "[red]x" in titles[a] and titles[a].endswith("1 doc")
    assert titles[b].startswith("B") and titles[b].endswith("2 docs")
    assert titles[a].index("1 doc") == titles[b].index("2 docs")  # counts line up
    assert [value for _, value in choices][2:] == [SEPARATOR, NEW, DELETE, QUIT]
    assert [title for title, value in choices if value in (NEW, DELETE, QUIT)] == [
        "+ New notebook",
        "− Delete a notebook",
        "Quit",
    ]


@pytest.mark.parametrize("answer", [QUIT, None])
def test_picker_quit_and_cancel(answer):
    core = FakeCore([make_notebook("A")])
    prompts = ScriptedPrompts(select=[answer])
    opened, _ = _run_picker(core, prompts)
    assert opened == []
    assert len(prompts.asked) == 1
    assert [c[0] for c in core.calls if c[0] not in ("list_notebooks", "list_sources")] == []


def test_picker_create_opens_new():
    core = FakeCore()
    prompts = ScriptedPrompts(select=[NEW, None], text=["Physics"])
    opened, _ = _run_picker(core, prompts)
    assert ("create_notebook", "Physics") in core.calls
    assert [nb.name for nb in opened] == ["Physics"]
    assert prompts.asked[1][:2] == ("text", "Notebook name")


def test_picker_create_clash_shows_error_and_returns_to_picker():
    core = FakeCore([make_notebook("Physics")])
    core.raises["create_notebook"] = DuplicateNotebookName(
        "A notebook named Physics already exists."
    )
    prompts = ScriptedPrompts(select=[NEW, None], text=["Physics"])
    opened, out = _run_picker(core, prompts)
    assert "A notebook named Physics already exists." in out
    assert opened == []
    assert [kind for kind, *_ in prompts.asked] == ["select", "text", "select"]


@pytest.mark.parametrize("name", [None, "", "   "])
def test_picker_create_blank_name_goes_back(name):
    core = FakeCore()
    prompts = ScriptedPrompts(select=[NEW, None], text=[name])
    opened, _ = _run_picker(core, prompts)
    assert opened == []
    assert not any(c[0] == "create_notebook" for c in core.calls)
    assert [kind for kind, *_ in prompts.asked] == ["select", "text", "select"]


def test_picker_delete_confirmed():
    nb, other = make_notebook("Physics"), make_notebook("Biology")
    core = FakeCore([nb, other])
    prompts = ScriptedPrompts(select=[DELETE, nb, None], confirm=[True])
    opened, _ = _run_picker(core, prompts)
    assert opened == []
    assert ("delete_notebook", nb.id) in core.calls
    kind, message, choices = prompts.asked[1]
    assert (kind, message) == ("select", "Delete which notebook?")
    assert choices == [("Physics", nb), ("Biology", other), ("Cancel", None)]
    assert prompts.asked[2][:2] == (
        "confirm",
        "Delete Physics and all its documents and chat?",
    )
    # Back at the picker, the deleted notebook is gone.
    assert nb not in [value for _, value in _picker_choices(prompts, 3)]


@pytest.mark.parametrize(
    "select, confirm", [([DELETE, "nb", None], [False]), ([DELETE, None, None], [])]
)
def test_picker_delete_declined_or_cancelled(select, confirm):
    nb = make_notebook("Physics")
    core = FakeCore([nb])
    select = [nb if s == "nb" else s for s in select]
    prompts = ScriptedPrompts(select=select, confirm=confirm)
    _run_picker(core, prompts)
    assert not any(c[0] == "delete_notebook" for c in core.calls)
    assert prompts.asked[-1][:2] == ("select", "Pick a notebook")


def test_picker_hides_delete_without_notebooks():
    prompts = ScriptedPrompts(select=[None])
    _run_picker(FakeCore(), prompts)
    assert [value for _, value in _picker_choices(prompts)] == [NEW, QUIT]


def _chat(nb, core, lines):
    console = _console()
    ctx = ChatContext(core, ScriptedPrompts(), console, nb)
    script = list(lines)

    def read_line():
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    chat_loop(ctx, read_line)
    return console.export_text(), script


def _msg(nb, role, text):
    return Message("id", nb.id, role, text, None, None, "2026-12-07T10:00:00+00:00")


def test_chat_loop_header_history_and_hint():
    nb = make_notebook("[bold]Physics")
    messages = [_msg(nb, "user", "what is spin?"), _msg(nb, "assistant", "Angular momentum.")]
    out, _ = _chat(nb, FakeCore([nb], messages={nb.id: messages}), ["/back"])
    first = out.splitlines()[0]
    assert "[bold]Physics" in first and "─" in first
    assert "› what is spin?" in out and "Angular momentum." in out
    assert "Add a PDF with /add <path>. /help lists commands." in out


def test_chat_header_strips_control_characters():
    nb = make_notebook("Phys\x1b[2Jics")
    out, _ = _chat(nb, FakeCore([nb]), ["/back"])
    assert "\x1b" not in out and "Phys[2Jics" in out.splitlines()[0]


def test_chat_loop_no_hint_with_sources():
    nb = make_notebook("Physics")
    core = FakeCore([nb], {nb.id: [make_source(nb.id, "a.pdf")]})
    out, _ = _chat(nb, core, ["/back"])
    assert "/add <path>" not in out


@pytest.mark.parametrize("lines", [["/back", "/help"], [EOFError(), "/help"]])
def test_chat_loop_back_and_ctrl_d(lines):
    nb = make_notebook("Physics")
    out, left = _chat(nb, FakeCore([nb]), lines)
    assert left == ["/help"]
    assert "Show this list" not in out


def test_chat_loop_ctrl_c_at_prompt_keeps_going():
    nb = make_notebook("Physics")
    out, left = _chat(nb, FakeCore([nb]), [KeyboardInterrupt(), "/help", "/back"])
    assert left == []
    assert "Show this list" in out


def test_chat_loop_ctrl_c_in_a_command_keeps_going(monkeypatch):
    import paperbookai.ui.screens as screens

    real = screens.handle_line
    calls = []

    def handle(ctx, line):
        calls.append(line)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return real(ctx, line)

    monkeypatch.setattr(screens, "handle_line", handle)
    nb = make_notebook("Physics")
    out, left = _chat(nb, FakeCore([nb]), ["/help", "/help", "/back"])
    assert calls == ["/help", "/help", "/back"] and left == []
    assert "Show this list" in out


def test_chat_loop_survives_an_unexpected_error_in_a_command(monkeypatch, caplog):
    import paperbookai.ui.screens as screens

    real = screens.handle_line
    calls = []

    def handle(ctx, line):
        calls.append(line)
        if len(calls) == 1:
            raise OSError("disk full")
        return real(ctx, line)

    monkeypatch.setattr(screens, "handle_line", handle)
    nb = make_notebook("Physics")
    with caplog.at_level("ERROR", logger="paperbookai.ui.screens"):
        out, left = _chat(nb, FakeCore([nb]), ["/docs", "/help", "/back"])
    assert calls == ["/docs", "/help", "/back"] and left == []
    assert "Something went wrong (OSError)" in out and "Show this list" in out
    assert any("disk full" in r.getMessage() for r in caplog.records)


# QuestionaryPrompts, driven through prompt_toolkit's pipe input.


@pytest.fixture
def pipe():
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    with create_pipe_input() as inp:
        yield inp, QuestionaryPrompts(input=inp, output=DummyOutput())


def test_questionary_select_returns_the_value_not_the_title(pipe):
    inp, prompts = pipe
    nb = make_notebook("Physics")
    inp.send_text("\r")
    assert prompts.select("Pick", [("Physics", nb), ("", SEPARATOR), ("Quit", QUIT)]) is nb


def test_questionary_select_skips_separator_and_maps_none(pipe):
    inp, prompts = pipe
    inp.send_text("\x1b[B\r")  # down arrow: past the separator to "Cancel"
    assert prompts.select("Pick", [("A", "a"), ("", SEPARATOR), ("Cancel", None)]) is None


def test_questionary_ctrl_c_is_none_or_false(pipe):
    inp, prompts = pipe
    inp.send_text("\x03")
    assert prompts.select("Pick", [("A", "a")]) is None
    inp.send_text("\x03")
    assert prompts.text("Name") is None
    inp.send_text("\x03")
    assert prompts.confirm("Sure?") is False


def test_questionary_confirm_defaults_to_no_and_text_reads(pipe):
    inp, prompts = pipe
    inp.send_text("\r")
    assert prompts.confirm("Sure?") is False
    inp.send_text("y")
    assert prompts.confirm("Sure?") is True
    inp.send_text("Physics\r")
    assert prompts.text("Name") == "Physics"


def test_questionary_ctrl_d_cancels_select(pipe):
    inp, prompts = pipe
    inp.send_text("\x04\r")  # Ctrl+D, then Enter in case it was swallowed
    assert prompts.select("Pick a notebook", [("A", "a"), ("Quit", QUIT)]) is None


def test_questionary_ctrl_d_cancels_the_delete_list(pipe):
    inp, prompts = pipe
    nb = make_notebook("Physics")
    inp.send_text("\x04\r")
    assert prompts.select("Delete which notebook?", [("Physics", nb), ("Cancel", None)]) is None


def test_questionary_ctrl_d_cancels_text_and_confirm_even_after_typing(pipe):
    inp, prompts = pipe
    inp.send_text("Phys\x04\r")
    assert prompts.text("Notebook name") is None
    inp.send_text("\x04y")
    assert prompts.confirm("Sure?") is False


def test_picker_ctrl_d_quits_through_questionary(pipe):
    inp, prompts = pipe
    core = FakeCore([make_notebook("Physics")])

    def open_chat(nb):  # fails fast instead of looping back to a picker with no input
        raise AssertionError(f"opened {nb.name}")

    inp.send_text("\x04\r")
    picker_loop(core, prompts, _console(), open_chat)


def _complete(text):
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from paperbookai.ui.screens import _ChatCompleter

    return [c.text for c in _ChatCompleter().get_completions(Document(text), CompleteEvent())]


def test_completer_offers_command_names_and_paths(tmp_path):
    assert _complete("/h") == ["/help"]
    assert _complete("/as") == ["/ask"]
    assert _complete("/re") == ["/remove", "/reindex"]
    (tmp_path / "paper.pdf").write_text("x")
    assert _complete(f"/add {tmp_path}/pa") == ["per.pdf"]
    assert _complete("what is /h") == []
    assert _complete("/docs x") == []


def test_chat_prompt_has_a_dim_hint_for_the_empty_line():
    from paperbookai.ui.screens import PLACEHOLDER

    for command in ("/ask", "/add", "/help"):
        assert command in PLACEHOLDER
