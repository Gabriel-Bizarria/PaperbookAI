"""Logging to <data>/logs/app.log with secret redaction.

One rotating file handler serves two loggers: the `paperbookai` logger, at the
configured level, and the root logger, where it takes only WARNING and above
from third-party libraries (chromadb, the anthropic and openai SDKs, httpx, ...).
Nothing goes to the console.
"""

import logging
from collections.abc import Iterable
from logging.handlers import RotatingFileHandler
from pathlib import Path

from paperbookai.errors import StorageError

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_APP_LOGGER = "paperbookai"


class RedactingFormatter(logging.Formatter):
    """Replaces secrets in the final text, including args and tracebacks."""
    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__(_FORMAT)
        self._secrets = [s for s in secrets if s]

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text


def _is_app_record(record: logging.LogRecord) -> bool:
    return record.name == _APP_LOGGER or record.name.startswith(_APP_LOGGER + ".")


class _AppLogHandler(RotatingFileHandler):
    """The app.log handler; its type marks the handlers this module added."""
    def filter(self, record: logging.LogRecord) -> bool:
        if not (_is_app_record(record) or record.levelno >= logging.WARNING):
            return False
        return bool(super().filter(record))


def close_logging() -> None:
    """Remove and close the handlers setup_logging added; leave all others alone."""
    for logger in (logging.getLogger(_APP_LOGGER), logging.getLogger()):
        for h in list(logger.handlers):
            if isinstance(h, _AppLogHandler):
                logger.removeHandler(h)
                h.close()


def setup_logging(
    data_dir: Path, level: str, secrets: Iterable[str] = ()
) -> logging.Logger:
    close_logging()

    log_file = data_dir / "logs" / "app.log"

    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = _AppLogHandler(
            log_file, maxBytes=5_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError as exc:
        raise StorageError(f"Cannot open log file {log_file}: {exc}") from exc
    handler.setFormatter(RedactingFormatter(secrets))

    log = logging.getLogger(_APP_LOGGER)
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False  # app records reach the handler once, through this logger

    logging.getLogger().addHandler(handler)  # third-party WARNING+ via propagation

    for noisy in ("chromadb", "httpx", "anthropic", "openai", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    return log
