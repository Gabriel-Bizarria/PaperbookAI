"""Exceptions shared across PaperbookAI."""


class PaperbookError(Exception):
    """Base class for errors the CLI can show to the user."""


class StorageError(PaperbookError):
    """Raised when the data folder or database cannot be used."""


class TokenizerError(PaperbookError):
    """The bundled tokenizer file is missing or damaged."""


class AlreadyRunning(StorageError):
    """Raised when another PaperbookAI process holds the data folder lock."""


class NotebookNotFound(PaperbookError):
    """Raised when a notebook does not exist."""


class SourceNotFound(PaperbookError):
    """Raised when a source (document) does not exist."""


class DuplicateNotebookName(PaperbookError):
    """Raised when a notebook name is already taken."""


class InvalidNotebookName(PaperbookError):
    """Raised when a notebook name is empty or otherwise not allowed."""
