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


class InvalidPdf(PaperbookError):
    """Raised when a file is missing, unreadable, encrypted or not a usable PDF."""


class NoTextInPdf(PaperbookError):
    """Raised when a PDF has no extractable text on any page."""


class IngestError(PaperbookError):
    """Raised when the embedding step returns something ingest cannot use."""


class DuplicateSource(PaperbookError):
    """Raised when a notebook already holds a PDF with the same content."""


class ReindexNeeded(PaperbookError):
    """Raised when a notebook's vectors come from a different embedding model."""


class ReindexBlocked(PaperbookError):
    """Raised when a notebook's PDF copies are missing or changed, so it cannot be reindexed."""


class InvalidQuestion(PaperbookError):
    """Raised when a question is empty or has no usable text."""


class AnswerCutOff(PaperbookError):
    """Raised when a model reply stopped before it finished, so it cannot be used."""
