"""Command-line entry point for PaperbookAI."""

import sys
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

from rich.console import Console
from rich.text import Text

from paperbookai.config import load_app_config
from paperbookai.core import Paperbook
from paperbookai.datadir import DataLayout
from paperbookai.errors import PaperbookError
from paperbookai.logging_setup import setup_logging


def run(env: Mapping[str, str] | None = None, cwd_dotenv: str | Path | None = ".env") -> int:
    """Check config, prepare the data folder and logging, and open the library.

    Returns the exit code.
    """
    try:
        cfg = load_app_config(env=env, cwd_dotenv=cwd_dotenv)

        DataLayout(cfg.data_dir).ensure()
        logger = setup_logging(cfg.data_dir, cfg.log_level, secrets=[cfg.fuelix.api_key])

        with Paperbook.open(cfg) as paperbook:
            console = Console()
            errors = Console(stderr=True)

            for warning in paperbook.startup_warnings:
                errors.print(Text(warning, style="yellow"), soft_wrap=True)
            logger.info("startup")

            console.print(Text(f"PaperbookAI {version('paperbookai')}"), soft_wrap=True)
            console.print(Text(f"Data folder: {cfg.data_dir}", style="dim"), soft_wrap=True)

    except PaperbookError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    
    except KeyboardInterrupt:
        return 130
    
    return 0


def main() -> None:
    sys.exit(run())
