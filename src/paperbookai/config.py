"""Settings read from the environment and optional .env files."""

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from paperbookai.errors import PaperbookError

DEFAULT_BASE_URL = "https://api.fuelix.ai"
DEFAULT_DATA_DIR = "~/.paperbookai"
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


class ConfigError(PaperbookError):
    """Raised when required configuration is missing."""


@dataclass(frozen=True)
class FuelixConfig:
    api_key: str = field(repr=False)
    base_url: str


@dataclass(frozen=True)
class AppConfig:
    fuelix: FuelixConfig
    data_dir: Path
    log_level: str


def _first(layers: list[Mapping[str, str | None]], name: str) -> str:
    """Return the first non-blank value of `name` across the layers, else ''."""
    for layer in layers:
        value = (layer.get(name) or "").strip()
        if value:
            return value
    return ""


def load_app_config(
    env: Mapping[str, str] | None = None,
    cwd_dotenv: str | Path | None = ".env",
) -> AppConfig:
    """Load the app config.

    Layers, highest priority first: the environment, a .env in the current
    folder, then <data folder>/.env. The data folder itself is read from the
    first two layers only.
    """
    layers: list[Mapping[str, str | None]] = [os.environ if env is None else env]
    if cwd_dotenv is not None and Path(cwd_dotenv).exists():
        layers.append(dotenv_values(cwd_dotenv))

    data_dir = Path(_first(layers, "PAPERBOOKAI_DATA_DIR") or DEFAULT_DATA_DIR).expanduser().resolve()
    data_dotenv = data_dir / ".env"
    if data_dotenv.exists():
        layers.append(dotenv_values(data_dotenv))

    key_layer = next((x for x in layers if (x.get("FUELIX_API_KEY") or "").strip()), None)
    if key_layer is None:
        raise ConfigError(
            "FUELIX_API_KEY is not set. Set it in one of these places: "
            "export FUELIX_API_KEY=..., a .env file in the current folder, "
            f"or {data_dotenv}."
        )
    api_key = _first([key_layer], "FUELIX_API_KEY")
    base_url = _first([key_layer], "FUELIX_BASE_URL") or DEFAULT_BASE_URL

    log_level = (_first(layers, "PAPERBOOKAI_LOG_LEVEL") or "INFO").upper()
    if log_level not in LOG_LEVELS:
        raise ConfigError(
            f"PAPERBOOKAI_LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}, got {log_level!r}."
        )
    return AppConfig(
        fuelix=FuelixConfig(api_key=api_key, base_url=base_url.rstrip("/")),
        data_dir=data_dir,
        log_level=log_level,
    )
