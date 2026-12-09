from fake_core import FakeCore, ScriptedPrompts, make_notebook
from paperbookai.ui.commands import COMMANDS, ChatContext, handle_line
from paperbookai.ui.style import make_console


def _setup():
    nb = make_notebook("Papers")
    core = FakeCore([nb])
    console = make_console(record=True, width=80)
    ctx = ChatContext(core, ScriptedPrompts(), console, nb)
    return ctx, core, nb


def _out(ctx):
    return ctx.console.export_text()


def test_unknown_command():
    ctx, _, _ = _setup()
    assert handle_line(ctx, "/foo bar") is True
    assert "Unknown command /foo. /help lists them." in _out(ctx)


def test_help_lists_commands():
    ctx, _, _ = _setup()
    handle_line(ctx, "/help")
    out = _out(ctx)
    for usage, text in COMMANDS.items():
        assert usage in out and text in out
    assert "Anything else is a question about this notebook's documents." in out


def test_help_names_are_not_cyan():
    nb = make_notebook("Papers")
    console = make_console(record=True, width=80, force_terminal=False, color_system="standard")
    ctx = ChatContext(FakeCore([nb]), ScriptedPrompts(), console, nb)
    handle_line(ctx, "/help")
    out = console.export_text(styles=True)
    assert "\x1b[36m" not in out and "\x1b[1m/help" in out


def test_back_returns_false_question_goes_to_stream():
    ctx, core, nb = _setup()
    assert handle_line(ctx, "/back") is False
    assert handle_line(ctx, "   ") is True
    assert not core.calls
    assert handle_line(ctx, "what?") is True
    assert ("ask", nb.id, "what?") in core.calls
