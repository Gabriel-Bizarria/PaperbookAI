import time
from pathlib import Path

import pytest
from fake_core import FakeCore, ScriptedPrompts, make_notebook, make_source
from paperbookai.errors import DuplicateSource, ReindexBlocked
from paperbookai.models import AddResult, IngestStage, ReindexProgress, ReindexResult
from paperbookai.ui.commands import COMMANDS, ChatContext, handle_line, parse_path
from paperbookai.ui.style import make_console


def _setup(sources=(), confirm=()):
    nb = make_notebook("Papers")
    core = FakeCore([nb], {nb.id: list(sources)})
    console = make_console(record=True, width=80)
    ctx = ChatContext(core, ScriptedPrompts(confirm=list(confirm)), console, nb)
    return ctx, core, nb


def _out(ctx):
    return ctx.console.export_text()


@pytest.mark.parametrize(
    "arg, expected",
    [
        ("~/p/a.pdf", Path.home() / "p/a.pdf"),
        ("'/tmp/my paper.pdf'", Path("/tmp/my paper.pdf")),
        ('"/tmp/my paper.pdf"', Path("/tmp/my paper.pdf")),
        ("/tmp/my\\ paper.pdf ", Path("/tmp/my paper.pdf")),
    ],
)
def test_parse_path(arg, expected):
    assert parse_path(arg) == expected


def test_parse_path_unbalanced_quote_is_taken_literally():
    assert parse_path("~/O'Brien 2020.pdf ") == Path.home() / "O'Brien 2020.pdf"


@pytest.mark.parametrize("arg", ["", "   ", "''"])
def test_parse_path_invalid(arg):
    with pytest.raises(ValueError):
        parse_path(arg)


def test_add_missing_file():
    ctx, core, _ = _setup()
    handle_line(ctx, "/add /nope.pdf")
    assert "File not found: /nope.pdf" in _out(ctx)
    assert not [c for c in core.calls if c[0] == "add_pdf"]


def test_add_unbalanced_quote_reports_missing_file_not_usage():
    ctx, core, _ = _setup()
    handle_line(ctx, "/add /nope/O'Brien 2020.pdf")
    out = _out(ctx)
    assert "File not found: /nope/O'Brien 2020.pdf" in out and "Usage" not in out


def test_add_unbalanced_quote_adds_existing_file(tmp_path):
    ctx, core, _ = _setup()
    pdf = tmp_path / "O'Brien 2020.pdf"
    pdf.write_bytes(b"x")
    handle_line(ctx, f"/add {pdf}")
    assert ("add_pdf", ctx.notebook.id, pdf) in core.calls


def test_add_without_argument():
    ctx, core, _ = _setup()
    handle_line(ctx, "/add")
    assert "Usage: /add <path to a PDF>" in _out(ctx)
    assert not core.calls


def test_add_success_and_skipped(tmp_path):
    ctx, core, nb = _setup()
    pdf = tmp_path / "bert.pdf"
    pdf.write_bytes(b"x")
    core.add_result = AddResult(make_source(nb.id, "bert.pdf", pages=16), (16,))
    core.add_stages = [IngestStage.READING, IngestStage.SAVING]
    handle_line(ctx, f"/add {pdf}")
    out = _out(ctx)
    assert "✓ Added bert.pdf (16 pages)" in out
    assert "! Skipped page 16 (no text)" in out


def test_add_one_page_is_singular(tmp_path):
    ctx, core, nb = _setup()
    pdf = tmp_path / "one.pdf"
    pdf.write_bytes(b"x")
    core.add_result = AddResult(make_source(nb.id, "one.pdf", pages=1), ())
    handle_line(ctx, f"/add {pdf}")
    out = _out(ctx)
    assert "✓ Added one.pdf (1 page)" in out and "1 pages" not in out


def test_add_skipped_plural(tmp_path):
    ctx, core, nb = _setup()
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"x")
    core.add_result = AddResult(make_source(nb.id, "a.pdf"), (3, 7))
    handle_line(ctx, f"/add '{pdf}'")
    assert "! Skipped pages 3, 7 (no text)" in _out(ctx)


def test_add_duplicate_prints_core_message(tmp_path):
    ctx, core, _ = _setup()
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"x")
    core.raises["add_pdf"] = DuplicateSource("x is already in this notebook (as x).")
    handle_line(ctx, f"/add {pdf}")
    out = _out(ctx)
    assert "x is already in this notebook (as x)." in out
    assert "Added" not in out


def test_add_ctrl_c(tmp_path):
    ctx, core, _ = _setup()
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"x")
    core.raises["add_pdf"] = KeyboardInterrupt()
    assert handle_line(ctx, f"/add {pdf}") is True
    assert "Stopped; nothing was added." in _out(ctx)


def test_add_brackets_in_filename_literal(tmp_path):
    ctx, core, nb = _setup()
    pdf = tmp_path / "paper[1].pdf"
    pdf.write_bytes(b"x")
    core.add_result = AddResult(make_source(nb.id, "paper[1].pdf"), ())
    handle_line(ctx, f"/add {pdf}")
    assert "✓ Added paper[1].pdf (3 pages)" in _out(ctx)


def test_docs_table_and_brackets():
    nb = make_notebook("Papers")
    sources = [make_source(nb.id, "paper[1].pdf", skipped=(2,)), make_source(nb.id, "b.pdf")]
    ctx, _, _ = _setup(sources)
    handle_line(ctx, "/docs")
    out = _out(ctx)
    for piece in ["paper[1].pdf", "b.pdf", "1", "2", "—", "2026-12-07", "Skipped", "Pages"]:
        assert piece in out


@pytest.fixture
def local_tz(monkeypatch):
    def use(name: str) -> None:
        monkeypatch.setenv("TZ", name)
        time.tzset()

    yield use
    monkeypatch.undo()
    time.tzset()


def test_docs_added_shows_local_date(local_tz):
    local_tz("America/Los_Angeles")  # UTC-8 in December
    nb = make_notebook("Papers")
    late = make_source(nb.id, "a.pdf", created_at="2026-12-07T02:00:00+00:00")
    ctx, _, _ = _setup([late])
    handle_line(ctx, "/docs")
    out = _out(ctx)
    assert "2026-12-06" in out and "2026-12-07" not in out


def test_docs_empty():
    ctx, _, _ = _setup()
    handle_line(ctx, "/docs")
    assert "No documents yet." in _out(ctx)


def _two_sources():
    nb_id = "x"
    return [make_source(nb_id, "a.pdf"), make_source(nb_id, "b.pdf")]


def test_remove_by_number_confirmed():
    sources = _two_sources()
    ctx, core, _ = _setup(sources, confirm=[True])
    handle_line(ctx, "/remove 2")
    assert ("remove_source", sources[1].id) in core.calls
    assert isinstance(ctx.prompts, ScriptedPrompts)
    assert ctx.prompts.asked[0][1] == "Remove b.pdf and its chunks?"
    assert "✓ Removed b.pdf" in _out(ctx)


def test_remove_by_name_case_insensitive():
    sources = _two_sources()
    ctx, core, _ = _setup(sources, confirm=[True])
    handle_line(ctx, "/remove B.PDF")
    assert ("remove_source", sources[1].id) in core.calls


@pytest.mark.parametrize("quoted", ['"my paper.pdf"', "'my paper.pdf'", '  "my paper.pdf"  '])
def test_remove_quoted_filename(quoted):
    sources = [make_source("x", "my paper.pdf"), make_source("x", "b.pdf")]
    ctx, core, _ = _setup(sources, confirm=[True])
    handle_line(ctx, f"/remove {quoted}")
    assert ("remove_source", sources[0].id) in core.calls
    assert "✓ Removed my paper.pdf" in _out(ctx)


def test_remove_empty_quotes_is_usage():
    ctx, core, _ = _setup(_two_sources())
    handle_line(ctx, '/remove ""')
    assert "Usage: /remove <number or filename>" in _out(ctx)
    assert not [c for c in core.calls if c[0] == "remove_source"]


def test_remove_ambiguous_name():
    sources = [make_source("x", "a.pdf"), make_source("x", "a.pdf")]
    ctx, core, _ = _setup(sources)
    handle_line(ctx, "/remove a.pdf")
    assert "More than one document is named a.pdf; use its number from /docs." in _out(ctx)
    assert not [c for c in core.calls if c[0] == "remove_source"]


def test_remove_no_match():
    ctx, _, _ = _setup(_two_sources())
    handle_line(ctx, "/remove 9")
    assert "No document 9 in this notebook. /docs lists them." in _out(ctx)


@pytest.mark.parametrize("answer", [False, None])
def test_remove_declined_or_cancelled(answer):
    ctx, core, _ = _setup(_two_sources(), confirm=[answer])
    handle_line(ctx, "/remove 1")
    assert not [c for c in core.calls if c[0] == "remove_source"]
    assert "Removed" not in _out(ctx)


def test_remove_without_argument():
    ctx, _, _ = _setup()
    handle_line(ctx, "/remove")
    assert "Usage: /remove <number or filename>" in _out(ctx)


def test_reindex_progress_and_result():
    nb = make_notebook("Papers")
    a = make_source(nb.id, "a.pdf", skipped=(3,))
    ctx, core, _ = _setup([a])
    core.reindex_steps = [ReindexProgress(1, 2, "a.pdf"), ReindexProgress(2, 2, "b.pdf")]
    core.reindex_result = ReindexResult(2, 40, {a.id: (3,)})
    handle_line(ctx, "/reindex")
    out = _out(ctx)
    assert "✓ Reindexed 2 documents (40 chunks)" in out
    assert "! a.pdf: skipped page 3 (no text)" in out


def test_reindex_blocked():
    ctx, core, _ = _setup()
    core.raises["reindex"] = ReindexBlocked("Cannot reindex: a.pdf is missing.")
    handle_line(ctx, "/reindex")
    assert "Cannot reindex: a.pdf is missing." in _out(ctx)


def test_reindex_ctrl_c():
    ctx, core, _ = _setup()
    core.raises["reindex"] = KeyboardInterrupt()
    handle_line(ctx, "/reindex")
    assert "Stopped; the old index is kept." in _out(ctx)


def test_reindex_ctrl_c_after_success_still_reports_success():
    nb = make_notebook("Papers")
    a = make_source(nb.id, "a.pdf", skipped=(3,))
    ctx, core, _ = _setup([a])
    core.reindex_result = ReindexResult(1, 10, {a.id: (3,)})
    core.raises["list_sources"] = KeyboardInterrupt()
    handle_line(ctx, "/reindex")
    out = _out(ctx)
    assert "✓ Reindexed 1 documents (10 chunks)" in out
    assert f"! {a.id}: skipped page 3 (no text)" in out
    assert "Stopped" not in out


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
    assert "start a question with /ask" in out


def test_help_names_are_not_cyan():
    nb = make_notebook("Papers")
    console = make_console(record=True, width=80, force_terminal=False, color_system="standard")
    ctx = ChatContext(FakeCore([nb]), ScriptedPrompts(), console, nb)
    handle_line(ctx, "/help")
    out = console.export_text(styles=True)
    assert "\x1b[36m" not in out and "\x1b[1m/docs" in out


def test_control_characters_are_stripped_from_filenames_and_errors(tmp_path):
    nb = make_notebook("Papers")
    bad = "a\x1b[31m.pdf"
    ctx, core, _ = _setup([make_source(nb.id, bad)])
    handle_line(ctx, "/docs")
    core.raises["reindex"] = ReindexBlocked("Cannot \x1b[2Jreindex")
    handle_line(ctx, "/reindex")
    handle_line(ctx, "/add /nope/\x1b[32mx.pdf")
    out = _out(ctx)
    assert "\x1b" not in out
    assert "a[31m.pdf" in out and "Cannot [2Jreindex" in out


def test_back_returns_false_and_blank_does_nothing():
    ctx, core, nb = _setup()
    assert handle_line(ctx, "/back") is False
    assert handle_line(ctx, "   ") is True
    assert not core.calls


def test_ask_sends_the_question_to_the_stream():
    ctx, core, nb = _setup()
    assert handle_line(ctx, "/ask  what?  ") is True
    assert ("ask", nb.id, "what?") in core.calls


def test_ask_without_a_question_shows_usage():
    ctx, core, _ = _setup()
    handle_line(ctx, "/ask")
    assert "Usage: /ask <question>" in _out(ctx)
    assert not core.calls


def test_text_without_a_command_is_not_asked():
    ctx, core, _ = _setup()
    handle_line(ctx, "what?")
    assert "Start a question with /ask." in _out(ctx)
    assert not core.calls
