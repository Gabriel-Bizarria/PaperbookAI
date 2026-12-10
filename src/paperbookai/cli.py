"""Command-line entry point for PaperbookAI."""

import logging
import sys
from collections.abc import Callable, Mapping
from importlib.metadata import version
from pathlib import Path
from rich.console import Console
from rich.text import Text
from paperbookai.config import load_app_config
from paperbookai.core import Paperbook
from paperbookai.datadir import DataLayout
from paperbookai.errors import PaperbookError
from paperbookai.logging_setup import setup_logging
from paperbookai.ui import screens
from paperbookai.ui.style import Core, make_console

def _is_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def run(
    env: Mapping[str, str] | None = None,
    cwd_dotenv: str | Path | None = ".env",
    interactive: Callable[[Core, Console], None] | None = None,
) -> int:
    """Check config, prepare the data folder and logging, then run the interactive part.

    `interactive` defaults to the notebook picker; tests pass a stub. Returns the exit code.
    """
    try:
        cfg = load_app_config(env=env, cwd_dotenv=cwd_dotenv)

        DataLayout(cfg.data_dir).ensure()
        logger = setup_logging(cfg.data_dir, cfg.log_level, secrets=[cfg.fuelix.api_key])

        with Paperbook.open(cfg) as paperbook:
            console = make_console()
            errors = make_console(stderr=True)

            for warning in paperbook.startup_warnings:
                errors.print(Text(warning, style="warn"), soft_wrap=True)
            logger.info("startup")

            console.print(Text(f"PaperbookAI {version('paperbookai')}"), soft_wrap=True)
            console.print(Text(f"Data folder: {cfg.data_dir}", style="muted"), soft_wrap=True)

            if interactive is None:
                if not _is_terminal():
                    print("paperbookai needs an interactive terminal.", file=sys.stderr)
                    return 1
                interactive = screens.interactive
            
            console.print()
            interactive(paperbook, console)

    except PaperbookError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    
    except KeyboardInterrupt:
        return 130

    except Exception as exc:  # anything unexpected: a plain message, not a traceback
        logging.getLogger(__name__).error(
            "Unexpected error: %s: %s", type(exc).__name__, exc
        )
        logging.getLogger(__name__).debug("Traceback", exc_info=True)
        print(f"Unexpected error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    return 0


def main() -> None:
    sys.exit(run())
