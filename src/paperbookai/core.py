import fcntl
import logging
import os
import secrets
from collections.abc import Callable
from datetime import UTC, datetime
from uuid import uuid4
from paperbookai.config import AppConfig
from paperbookai.datadir import DataLayout
from paperbookai.errors import (
    AlreadyRunning,
    InvalidNotebookName,
    NotebookNotFound,
    PaperbookError,
    SourceNotFound,
    StorageError,
)
from paperbookai.models import EMBEDDING_MODEL, Message, Notebook, Source
from paperbookai.storage.db import Database
from paperbookai.storage.files import PdfStore
from paperbookai.storage.vectors import VectorStore

log = logging.getLogger("paperbookai.core")

"""The Paperbook core: notebook lifecycle, startup sweep and process lock."""

class Paperbook:
    """Single entry point for the CLI. Use from one thread only."""

    def __init__(
        self,
        db: Database,
        vectors: VectorStore,
        files: PdfStore,
        lock_fd: int,
    ) -> None:
        self._db = db
        self._vectors = vectors
        self._files = files
        self._lock_fd: int | None = lock_fd
        self.startup_warnings: tuple[str, ...] = ()

    @classmethod
    def open(cls, config: AppConfig) -> "Paperbook":
        layout = DataLayout(config.data_dir)
        layout.ensure()

        try:
            fd = os.open(layout.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise StorageError(
                f"Cannot open lock file {layout.lock_path}: {exc}"
            ) from exc
        
        db: Database | None = None

        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AlreadyRunning("PaperbookAI is already running") from exc
            except OSError as exc:
                raise StorageError(f"Cannot lock {layout.lock_path}: {exc}") from exc
            
            db = Database.open(layout.db_path)

            book = cls(
                db,
                VectorStore(layout.chroma_dir),
                PdfStore(layout.files_dir),
                fd,
            )

            try:
                book._sweep()
            except PaperbookError:
                raise
            except Exception as exc:
                raise StorageError(
                    f"Startup cleanup failed in {layout.root}: {exc}"
                ) from exc
            return book
        
        except BaseException:
            try:
                if db is not None:
                    db.close()
            finally:
                os.close(fd)  # closing the descriptor releases the lock
            raise

    def close(self) -> None:
        try:
            self._db.close()
        finally:
            if self._lock_fd is not None:
                os.close(self._lock_fd)  # closing the descriptor releases the lock
                self._lock_fd = None

    def __enter__(self) -> "Paperbook":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # Notebooks

    def create_notebook(self, name: str) -> Notebook:
        name = name.strip()
        if not name:
            raise InvalidNotebookName("Notebook name cannot be empty")
        
        nb_id = uuid4().hex
        nb = Notebook(
            id=nb_id,
            name=name,
            embedding_model=EMBEDDING_MODEL,
            collection=_new_collection_name(nb_id),
            created_at=datetime.now(UTC).isoformat(),
        )

        self._db.insert_notebook(nb)
        return nb

    def list_notebooks(self) -> list[Notebook]:
        return self._db.list_notebooks()

    def get_notebook(self, notebook_id: str) -> Notebook:
        nb = self._db.get_notebook(notebook_id)
        if nb is None:
            raise NotebookNotFound(notebook_id)
        return nb

    def delete_notebook(self, notebook_id: str) -> None:
        nb = self.get_notebook(notebook_id)
        self._db.delete_notebook(nb.id)

        # The row is gone, so the delete has happened; a failed cleanup is left to the sweep.
        _try_remove(
            "Cleanup",
            f"collection {nb.collection}",
            self._vectors.delete_collection,
            nb.collection,
        )
        _try_remove(
            "Cleanup",
            f"file folder of notebook {nb.id}",
            self._files.delete_notebook,
            nb.id,
        )

    # Sources
    def list_sources(self, notebook_id: str) -> list[Source]:
        self.get_notebook(notebook_id)
        return self._db.list_sources(notebook_id)

    def remove_source(self, source_id: str) -> None:
        src = self._db.get_source(source_id)

        if src is None:
            raise SourceNotFound(source_id)
        
        nb = self.get_notebook(src.notebook_id)
        self._db.delete_source(src.id)

        # The row is gone, so the removal has happened; a failed cleanup is left to the sweep.
        _try_remove(
            "Cleanup",
            f"chunks of {src.id} in notebook {nb.id}",
            self._vectors.delete_source,
            nb.collection,
            src.id,
        )
        _try_remove(
            "Cleanup",
            f"PDF {src.id} in notebook {nb.id}",
            self._files.delete_pdf,
            nb.id,
            src.id,
        )

    # Chat
    def list_messages(self, notebook_id: str) -> list[Message]:
        self.get_notebook(notebook_id)
        return self._db.list_messages(notebook_id)

    # Startup sweep
    def _sweep(self) -> None:
        """Remove leftovers, one best-effort removal at a time, and warn about gaps."""
        db, vectors, files = self._db, self._vectors, self._files
        live = db.collections()

        for name in vectors.collection_names():
            if name.startswith("nb-") and name not in live:
                _try_remove(
                    "Sweep",
                    f"orphan collection {name}",
                    vectors.delete_collection,
                    name,
                )

        known = db.notebook_ids()

        for nb_id in files.notebook_ids() - known:  # only uuid-hex folder names
            _try_remove(
                "Sweep", f"orphan file folder {nb_id}", files.delete_notebook, nb_id
            )

        warnings: list[str] = []

        for nb in db.list_notebooks():
            rows = db.source_ids(nb.id)
            pdfs = files.pdf_ids(nb.id)
            chunks = vectors.source_ids(nb.collection)
            
            for src_id in pdfs - rows:
                _try_remove(
                    "Sweep",
                    f"orphan PDF {src_id} in notebook {nb.id}",
                    files.delete_pdf,
                    nb.id,
                    src_id,
                )
            for src_id in chunks - rows:
                _try_remove(
                    "Sweep",
                    f"orphan chunks of {src_id} in notebook {nb.id}",
                    vectors.delete_source,
                    nb.collection,
                    src_id,
                )
            for src_id in rows:
                if src_id in pdfs and src_id in chunks:
                    continue
                src = db.get_source(src_id)
                missing = " and ".join(
                    part
                    for part, ok in (
                        ("PDF", src_id in pdfs),
                        ("chunks", src_id in chunks),
                    )
                    if not ok
                )
                msg = f"{src.filename if src else src_id}: {missing} missing"
                warnings.append(msg)
                log.warning(
                    "Source %s in notebook %s: %s missing", src_id, nb.id, missing
                )
        for temp in files.temp_files():
            _try_remove(
                "Sweep", f"temporary file {temp}", temp.unlink, True
            )  # missing_ok=True
        self.startup_warnings = tuple(warnings)


def _new_collection_name(notebook_id: str) -> str:
    return f"nb-{notebook_id}-{secrets.token_hex(4)}"


def _try_remove(
    context: str, what: str, remove: Callable[..., object], *args: object
) -> None:
    """Run one best-effort removal; on failure log a warning and carry on."""
    try:
        remove(*args)
    except Exception as exc:
        log.warning("%s could not remove %s: %s", context, what, exc)
    else:
        log.info("%s removed %s", context, what)
