"""Exceptions shared across PaperbookAI."""


class PaperbookError(Exception):
    """Base class for errors the CLI can show to the user."""


class StorageError(PaperbookError):
    """Raised when the data folder or database cannot be used."""


class TokenizerError(PaperbookError):
    """The bundled tokenizer file is missing or damaged."""
