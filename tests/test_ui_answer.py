import re
from dataclasses import replace

import pytest
from fake_core import FakeCore, make_citation, make_notebook
from paperbookai.errors import AnswerCutOff, InvalidQuestion
from paperbookai.llm import FuelixError
from paperbookai.models import AnswerDone, AnswerSources, Message, SearchStarted, TextDelta
from paperbookai.ui.answer import (
    _LiveAnswer,
    format_pages,
    print_answer,
    print_history,
    stream_answer,
)
from paperbookai.ui.style import make_console


def _plain():
    return make_console(record=True, width=80)


def _colour():
    return make_console(record=True, width=80, force_terminal=True, color_system="standard")


def _colour_file():
    # Colours without a terminal: Live draws nothing, so the recording holds only the
    # final print. (A terminal recording also keeps every Live frame it later erases.)
    return make_console(record=True, width=80, force_terminal=False, color_system="standard")


def _msg(role, text, citations=None):
    return Message("id", "nb", role, text, citations, None, "2026-12-07T10:00:00+00:00")


def test_format_pages_single_and_range():
    assert format_pages(make_citation(1, start=5, end=5)) == "p. 5"
    assert format_pages(make_citation(1, start=4, end=5)) == "p. 4–5"


def test_print_answer_with_sources():
    console = _plain()
    print_answer(console, "Heads split **subspaces** [S1].", [make_citation(1, "attention.pdf", 5, 5)])
    out = console.export_text()
    assert "subspaces" in out and "**" not in out
    assert "Sources" in out and "[S1] attention.pdf p. 5" in out


def test_marker_is_cyan_in_answer_and_sources():
    console = _colour()
    print_answer(console, "Text [S1].", [make_citation(1)])
    out = console.export_text(styles=True)
    assert out.count("\x1b[36m") >= 2


def test_not_found_is_dim_without_sources():
    console = _colour()
    print_answer(console, "not found in this notebook", [])
    out = console.export_text(styles=True)
    assert "\x1b[2m" in out and "not found in this notebook" in out and "Sources" not in out


def test_answer_with_brackets_is_not_markup():
    console = _plain()
    print_answer(console, "Use x[red]y[/red] here.", [])
    assert "x[red]y[/red]" in console.export_text()


def test_history_shows_last_three_exchanges():
    messages = []
    for i in range(1, 5):
        messages.append(_msg("user", f"q{i}"))
        cites = (make_citation(1),) if i == 4 else None
        messages.append(_msg("assistant", f"a{i} [S1]" if i == 4 else f"a{i}", cites))
    console = _plain()
    print_history(console, messages)
    out = console.export_text()
    assert "q1" not in out and "› q2" in out and "› q4" in out and "[S1]" in out


def test_history_user_message_with_none_citations_ok():
    console = _plain()
    print_history(console, [_msg("user", "q"), replace(_msg("assistant", "answer"), citations=None)])
    out = console.export_text()
    assert "› q" in out and "answer" in out and "Sources" not in out


def _setup():
    nb = make_notebook("Papers")
    return FakeCore([nb]), nb


_DONE = AnswerDone(Message("m", "nb", "assistant", "", None, None, "2026-12-07T10:00:00+00:00"))


def test_stream_prints_answer_once_with_sources():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [
        TextDelta("Heads "),
        TextDelta("split [S1]."),
        "save",
        AnswerSources((make_citation(1, "a.pdf", 2, 3),), False),
        _DONE,
    ]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert out.count("Heads split") == 1 and "[S1] a.pdf p. 2–3" in out
    assert "cites no sources" not in out


def test_stream_shows_each_search_in_dim_text_before_the_answer():
    core, nb = _setup()
    console = _colour_file()
    core.ask_script = [
        SearchStarted("attention heads"),
        SearchStarted("dropout rate"),
        TextDelta("Answer [S1]."),
        "save",
        AnswerSources((make_citation(1, "a.pdf", 2, 2),), False),
        _DONE,
    ]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text(styles=True)
    assert "\x1b[2m  Searching: attention heads" in out
    assert "\x1b[2m  Searching: dropout rate" in out
    assert out.index("Searching: attention heads") < out.index("Searching: dropout rate")
    assert out.index("Searching: dropout rate") < out.index("Answer")
    assert out.count("Answer") == 1


def test_search_query_cannot_inject_terminal_controls():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [
        SearchStarted("x\x1b[31mred\x07"),
        TextDelta("Done."),
        "save",
        AnswerSources((), False),
        _DONE,
    ]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert "\x1b" not in out and "\x07" not in out and "Searching: x" in out


def test_stream_uncited_prints_warning():
    core, nb = _setup()
    console = _colour_file()
    core.ask_script = [TextDelta("An answer."), "save", AnswerSources((), True), _DONE]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text(styles=True)
    assert "This answer cites no sources from the notebook." in out
    assert "\x1b[33mThis answer cites no sources" in out
    assert out.count("An answer.") == 1


def test_stream_not_found_is_dim_once():
    core, nb = _setup()
    console = _colour_file()
    core.ask_script = [TextDelta("not found in this notebook"), "save", AnswerSources((), False), _DONE]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text(styles=True)
    assert out.count("not found in this notebook") == 1 and "\x1b[2m" in out
    assert "Sources" not in out


def test_long_answer_appears_once():
    core, nb = _setup()
    console = make_console(record=True, width=40, height=5)
    lines = [f"line {i}" for i in range(40)]
    core.ask_script = [TextDelta(line + "\n\n") for line in lines] + [
        "save",
        AnswerSources((), False),
        _DONE,
    ]
    stream_answer(console, core, nb.id, "q")
    out = "\n".join(line.rstrip() for line in console.export_text().splitlines()) + "\n"
    assert out.count("line 39") == 1 and out.count("line 0\n") == 1


def test_answer_with_markup_is_not_parsed():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [TextDelta("x[red]y[/red] z"), "save", AnswerSources((), False), _DONE]
    stream_answer(console, core, nb.id, "q")
    assert console.export_text().count("x[red]y[/red] z") == 1


def test_ctrl_c_closes_and_says_not_saved():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [TextDelta("Partial text"), KeyboardInterrupt()]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert core.last_answer is not None and core.last_answer.closed
    assert out.count("Partial text") == 1 and "Stopped, not saved." in out


def test_ctrl_c_after_save_says_already_saved():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [TextDelta("Done text"), "save", KeyboardInterrupt()]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert core.last_answer is not None and core.last_answer.closed
    assert out.count("Done text") == 1
    assert "Stopped; the answer was already saved." in out and "not saved" not in out


def test_ctrl_c_before_any_text():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [KeyboardInterrupt()]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert core.last_answer is not None and core.last_answer.closed
    assert "Stopped, not saved." in out and "Sources" not in out


def test_status_lines_are_dim():
    core, nb = _setup()
    console = _colour_file()
    core.ask_script = [TextDelta("Partial"), KeyboardInterrupt()]
    stream_answer(console, core, nb.id, "q")
    assert "\x1b[2mStopped, not saved." in console.export_text(styles=True)


def test_error_after_text_prints_message_and_not_saved():
    core, nb = _setup()
    console = _colour_file()
    core.ask_script = [TextDelta("Some"), FuelixError("Fuel iX is unavailable right now.")]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text(styles=True)
    assert core.last_answer is not None and core.last_answer.closed
    assert out.count("Some") == 1
    assert "\x1b[31mFuel iX is unavailable right now." in out
    assert "\x1b[2mNot saved." in out
    assert out.index("Some") < out.index("Fuel iX") < out.index("Not saved.")


def test_error_before_text_prints_only_message():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [InvalidQuestion("Ask a question first.")]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert core.last_answer is not None and core.last_answer.closed
    assert "Ask a question first." in out and "Not saved." not in out


def test_error_message_is_not_markup():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [InvalidQuestion("Bad [bold]thing[/bold].")]
    stream_answer(console, core, nb.id, "q")
    assert "Bad [bold]thing[/bold]." in console.export_text()


def test_answer_cut_off_is_not_saved():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [TextDelta("Long"), AnswerCutOff("The answer was cut off.")]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert out.count("Long") == 1
    assert "The answer was cut off." in out and "Not saved." in out


def test_error_after_save_prints_message_without_not_saved():
    core, nb = _setup()
    console = _plain()
    core.ask_script = [TextDelta("Saved text"), "save", FuelixError("Boom.")]
    stream_answer(console, core, nb.id, "q")
    out = console.export_text()
    assert out.count("Saved text") == 1 and "Boom." in out and "Not saved." not in out


@pytest.mark.parametrize(
    "text, marker_text",
    [
        ("Heads split [S1][S2].", "[S1][S2]"),
        ("Heads split [S1, S3].", "[S1, S3]"),
        ("Heads split [s2].", "[s2]"),
        ("Heads split [S1][S2, S3][S4].", "[S1][S2, S3][S4]"),
    ],
)
def test_marker_forms_render_clean_and_cyan(text, marker_text):
    cits = [make_citation(i) for i in range(1, 5)]
    plain = _plain()
    print_answer(plain, text, cits)
    shown = plain.export_text()
    assert "`" not in shown and text in shown
    colour = _colour_file()
    print_answer(colour, text, cits)
    out = colour.export_text(styles=True)
    assert f"\x1b[36m{marker_text}\x1b[0m" in out


def test_history_adjacent_markers_clean():
    console = _plain()
    print_history(
        console,
        [_msg("user", "q"), _msg("assistant", "Yes [S1][S2].", (make_citation(1), make_citation(2)))],
    )
    out = console.export_text()
    assert "Yes [S1][S2]." in out and "`" not in out


_SGR = re.compile(r"\x1b\[([0-9;]*)m")


def _colour_codes(styled: str) -> list[int]:
    codes = []
    for params in _SGR.findall(styled):
        codes += [int(p) for p in params.split(";") if p]
    return [c for c in codes if 30 <= c <= 38 or 40 <= c <= 48 or 90 <= c <= 107]


_RICH_MARKDOWN = """\
# Title

## Second

### Third

- bullet one
- bullet two

1. first
2. second

> a quote

A [link](https://example.com) here.

| a | b |
| - | - |
| 1 | 2 |

```python
def f():
    return "x"
```
"""


def test_markdown_adds_no_colour_of_its_own():
    console = _colour_file()
    print_answer(console, _RICH_MARKDOWN, [])
    out = console.export_text(styles=True)
    assert "bullet one" in out and "a quote" in out and "return" in out
    assert _colour_codes(out) == []


def test_inline_code_stays_cyan():
    console = _colour_file()
    print_answer(console, "Use `x` here.", [])
    assert _colour_codes(console.export_text(styles=True)) == [36]


def test_live_view_shows_thinking_until_text_arrives():
    console = _plain()
    view = _LiveAnswer()
    console.print(view)
    assert "Thinking…" in console.export_text()
    view.text = "Some text"
    console = _plain()
    console.print(view)
    out = console.export_text()
    assert "Some text" in out and "Thinking" not in out


def test_thinking_never_reaches_final_output():
    core, nb = _setup()
    for script in (
        [TextDelta("Answer."), "save", AnswerSources((), False), _DONE],
        [KeyboardInterrupt()],
        [InvalidQuestion("Nope.")],
    ):
        console = _colour_file()
        core.ask_script = script
        stream_answer(console, core, nb.id, "q")
        assert "Thinking" not in console.export_text(styles=True)


def test_escape_sequences_are_stripped_from_answer_and_sources():
    console = _colour_file()
    cit = make_citation(1, "bad\x1b[31mname.pdf")
    print_answer(console, "Escape \x1b[31mred\x1b[0m here\x07 [S1]", [cit])
    out = console.export_text(styles=True)
    assert "\x1b[31m" not in out
    assert "Escape [31mred[0m here" in out
    assert "bad[31mname.pdf" in out


def test_escape_sequences_stripped_in_history_and_errors():
    console = _colour_file()
    print_history(console, [_msg("user", "q\x1b[2Jx"), _msg("assistant", "a\x1b]0;t\x07b")])
    out = console.export_text(styles=True)
    assert "\x1b[2J" not in out and "\x1b]" not in out
    core, nb = _setup()
    core.ask_script = [InvalidQuestion("Bad \x1b[2Jthing")]
    console = _colour_file()
    stream_answer(console, core, nb.id, "q")
    out = console.export_text(styles=True)
    assert "\x1b[2J" not in out and "Bad [2Jthing" in out


def test_newlines_and_tabs_survive_cleaning():
    console = _plain()
    print_answer(console, "line one\n\nline\ttwo", [])
    out = console.export_text()
    assert "line one" in out and "line" in out and "two" in out
