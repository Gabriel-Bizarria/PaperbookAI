import logging
import subprocess
import sys
from logging.handlers import RotatingFileHandler

from paperbookai.logging_setup import close_logging, setup_logging


def read_log(tmp_path):
    for h in logging.getLogger("paperbookai").handlers:
        h.flush()
    return (tmp_path / "logs" / "app.log").read_text()


def test_writes_to_app_log_and_redacts_key(tmp_path):
    log = setup_logging(tmp_path, "INFO", secrets=["secret-123"])
    log.getChild("x").info("calling with key %s", "secret-123")
    try:
        raise RuntimeError("boom secret-123")
    except RuntimeError:
        log.exception("failed")
    text = read_log(tmp_path)
    assert "calling with key ***" in text and "boom ***" in text
    assert "secret-123" not in text


def test_debug_hidden_at_info(tmp_path):
    setup_logging(tmp_path, "INFO").debug("chunk text here")
    assert "chunk text here" not in read_log(tmp_path)


def test_setup_twice_does_not_duplicate_lines(tmp_path):
    setup_logging(tmp_path, "INFO")
    setup_logging(tmp_path, "INFO").info("once")
    assert read_log(tmp_path).count("once") == 1


def test_noisy_libraries_set_to_warning(tmp_path):
    setup_logging(tmp_path, "DEBUG")
    for name in ("chromadb", "httpx", "anthropic", "openai", "httpx2"):
        assert logging.getLogger(name).level == logging.WARNING, name


LOG_IN_FRESH_PROCESS = """
import logging, sys
from pathlib import Path
if sys.argv[2] == "setup":
    from paperbookai.logging_setup import setup_logging
    setup_logging(Path(sys.argv[1]), "INFO", secrets=["secret-123"])
    setup_logging(Path(sys.argv[1]), "INFO", secrets=["secret-123"])
logging.getLogger("some.library").warning("x secret-123")
logging.getLogger("other.library").info("quiet detail")
"""


def log_in_fresh_process(tmp_path, mode):
    """Log from a new interpreter, where no test-runner handler sits on the root logger."""
    return subprocess.run([sys.executable, "-c", LOG_IN_FRESH_PROCESS, str(tmp_path), mode],
                          capture_output=True, text=True, timeout=60, check=True)


def test_third_party_warnings_go_to_app_log_redacted_not_stderr(tmp_path):
    # Control: without setup_logging, Python's last-resort handler prints the warning,
    # so an empty stderr below really means our handler caught it.
    assert "x secret-123" in log_in_fresh_process(tmp_path, "none").stderr
    done = log_in_fresh_process(tmp_path, "setup")
    assert done.stdout == "" and done.stderr == ""
    text = (tmp_path / "logs" / "app.log").read_text()
    assert text.count("x ***") == 1 and "secret-123" not in text
    assert "quiet detail" not in text


def test_debug_level_keeps_third_party_debug_out(tmp_path):
    log = setup_logging(tmp_path, "DEBUG")
    log.debug("own debug")
    other = logging.getLogger("some.library")
    other.setLevel(logging.DEBUG)
    try:
        other.debug("library debug")
    finally:
        other.setLevel(logging.NOTSET)
    text = read_log(tmp_path)
    assert "own debug" in text and "library debug" not in text


def test_close_logging_keeps_foreign_root_handlers(tmp_path):
    foreign = logging.NullHandler()
    root = logging.getLogger()
    root.addHandler(foreign)
    try:
        setup_logging(tmp_path, "INFO")
        close_logging()
        assert foreign in root.handlers
        assert not [h for h in root.handlers + logging.getLogger("paperbookai").handlers
                    if isinstance(h, RotatingFileHandler)]
    finally:
        root.removeHandler(foreign)
