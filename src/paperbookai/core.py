import fcntl
import logging
import os
import secrets
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from paperbookai.ask import (
    ChatClient,
    Turn,
    answer_request,
    is_not_found,
    parse_citations,
    recent_turns,
    rewrite_request,
)
from paperbookai.config import AppConfig
from paperbookai.datadir import DataLayout
from paperbookai.errors import (
    AlreadyRunning,
    AnswerCutOff,
    DuplicateSource,
    InvalidNotebookName,
    InvalidQuestion,
    InvalidPdf,
    NotebookNotFound,
    PaperbookError,
    ReindexBlocked,
    ReindexNeeded,
    SourceNotFound,
    StorageError,
)
from paperbookai.ingest import Embedder, Prepared, prepare, read_pdf
from paperbookai.llm import FuelixLLM, text_of
from paperbookai.models import (
    ANSWER_MAX_TOKENS,
    ANSWER_MODEL,
    EMBEDDING_MODEL,
    NOT_FOUND_CUTOFF,
    NOT_FOUND_REPLY,
    REWRITE_MAX_TOKENS,
    REWRITE_MODEL,
    TOP_K,
    AddResult,
    AnswerDone,
    AnswerEvent,
    AnswerSources,
    Citation,
    IngestStage,
    Message,
    Notebook,
    ReindexProgress,
    ReindexResult,
    Source,
    TextDelta,
)
from paperbookai.retrieval import Retriever, SemanticRetriever
from paperbookai.storage.db import Database
from paperbookai.storage.files import PdfStore
from paperbookai.storage.vectors import Chunk, ChunkHit, VectorStore
from paperbookai.tokens import count_tokens

log = logging.getLogger("paperbookai.core")

"""The Paperbook core: notebook lifecycle, document ingest, startup sweep and process lock."""

_CLEAN_STOPS = frozenset({"end_turn", "stop_sequence"})


@dataclass
class _AskStats:
    """What the one INFO line per ask reports; filled in as the ask runs."""

    rewrote: bool = False
    hits: int = 0
    best: float | None = None
    outcome: str = (
        "pending"  # set to answered/not_found once saved, else on the way out
    )
    citations: int = 0


class Paperbook:
    """Single entry point for the CLI. Use from one thread only."""

    def __init__(
        self,
        db: Database,
        vectors: VectorStore,
        files: PdfStore,
        lock_fd: int,
        embedder: Embedder,
        chat: ChatClient,
    ) -> None:
        self._embedder = embedder
        self._chat = chat
        self._retriever: Retriever = SemanticRetriever(embedder, vectors)
        self._owned_client: FuelixLLM | None = None
        self._db = db
        self._vectors = vectors
        self._files = files
        self._lock_fd: int | None = lock_fd
        self.startup_warnings: tuple[str, ...] = ()

    @classmethod
    def open(
        cls,
        config: AppConfig,
        *,
        embedder: Embedder | None = None,
        chat: ChatClient | None = None,
    ) -> "Paperbook":
        layout = DataLayout(config.data_dir)
        layout.ensure()

        try:
            fd = os.open(layout.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise StorageError(
                f"Cannot open lock file {layout.lock_path}: {exc}"
            ) from exc
        
        db: Database | None = None
        client: FuelixLLM | None = None

        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise AlreadyRunning("PaperbookAI is already running") from exc
            except OSError as exc:
                raise StorageError(f"Cannot lock {layout.lock_path}: {exc}") from exc
            
            db = Database.open(layout.db_path)

            if embedder is None or chat is None:
                client = FuelixLLM(config.fuelix)  # one client serves each missing part
                if embedder is None:
                    embedder = client
                if chat is None:
                    chat = client
            
            book = cls(
                db,
                VectorStore(layout.chroma_dir),
                PdfStore(layout.files_dir),
                fd,
                embedder,
                chat,
            )

            book._owned_client = client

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
                if client is not None:
                    client.close()
            finally:
                try:
                    if db is not None:
                        db.close()
                finally:
                    os.close(fd)  # closing the descriptor releases the lock
            raise

    def close(self) -> None:
        try:
            if self._owned_client is not None:
                self._owned_client.close()
        finally:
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

    def add_pdf(
        self,
        notebook_id: str,
        path: Path,
        progress: Callable[[IngestStage], None] | None = None,
    ) -> AddResult:
        started = time.monotonic()
        nb = self.get_notebook(notebook_id)

        if nb.embedding_model != EMBEDDING_MODEL:
            raise ReindexNeeded(
                f"{nb.name} was indexed with {nb.embedding_model}; run /reindex first."
            )
        
        if progress:
            progress(IngestStage.READING)

        pdf = read_pdf(path)
        existing = self._db.find_source_by_sha256(nb.id, pdf.sha256)

        if existing is not None:
            raise DuplicateSource(
                f"{pdf.filename} is already in this notebook (as {existing.filename})."
            )
        
        prepared = prepare(
            pdf.data, pdf.filename, self._embedder, nb.embedding_model, progress
        )

        if progress:
            progress(IngestStage.SAVING)

        source_id = uuid4().hex
        chunks = _build_chunks(source_id, pdf.filename, prepared)

        source = Source(
            id=source_id,
            notebook_id=nb.id,
            kind="pdf",
            filename=pdf.filename,
            sha256=pdf.sha256,
            pages=prepared.page_count,
            skipped_pages=tuple(prepared.skipped_pages),
            created_at=datetime.now(UTC).isoformat(),
        )

        tokens = sum(count_tokens(c.text) for c in chunks)

        try:
            self._files.save(nb.id, source_id, pdf.data)
            self._vectors.add(nb.collection, chunks)
            self._db.insert_source(source)
        except BaseException:  # includes Ctrl+C: undo the writes, then re-raise
            # The row goes first (a no-op if the insert never happened), then chunks, then PDF.
            _try_remove(
                "Rollback", f"row {source_id}", self._db.delete_source, source_id
            )
            _try_remove(
                "Rollback",
                f"chunks of {source_id} in notebook {nb.id}",
                self._vectors.delete_source,
                nb.collection,
                source_id,
            )
            _try_remove(
                "Rollback",
                f"PDF {source_id} in notebook {nb.id}",
                self._files.delete_pdf,
                nb.id,
                source_id,
            )
            raise
        log.info(
            "Added %s (%s) to notebook %s: %d pages, skipped %s, %d chunks, %d tokens, %.1fs",
            source_id,
            pdf.filename,
            nb.id,
            prepared.page_count,
            list(prepared.skipped_pages),
            len(chunks),
            tokens,
            time.monotonic() - started,
        )
        return AddResult(source=source, skipped_pages=source.skipped_pages)

    def reindex(
        self,
        notebook_id: str,
        progress: Callable[[ReindexProgress], None] | None = None,
    ) -> ReindexResult:
        """Rebuild a notebook's chunks from its stored PDFs into a new collection."""
        started = time.monotonic()
        nb = self.get_notebook(notebook_id)
        sources = self._db.list_sources(nb.id)

        blocked: list[str] = []

        for src in sources:  # check everything before doing any work
            try:
                pdf = read_pdf(self._files.path(nb.id, src.id))
            except InvalidPdf:
                blocked.append(src.filename)
                continue
            if pdf.sha256 != src.sha256:
                blocked.append(src.filename)

        if blocked:
            many = len(blocked) > 1
            raise ReindexBlocked(
                f"Cannot reindex: the stored copy is missing or changed for "
                f"{', '.join(blocked)}; /remove {'them' if many else 'it'} first."
            )
        
        new_collection = _new_collection_name(nb.id)
        pages: dict[str, tuple[int, tuple[int, ...]]] = {}
        total_chunks = 0

        try:
            for done, src in enumerate(sources):
                if progress:
                    progress(ReindexProgress(done, len(sources), src.filename))

                pdf = read_pdf(self._files.path(nb.id, src.id))

                prepared = prepare(
                    pdf.data, src.filename, self._embedder, EMBEDDING_MODEL
                )

                chunks = _build_chunks(src.id, src.filename, prepared)
                self._vectors.add(new_collection, chunks)
                total_chunks += len(chunks)
                pages[src.id] = (prepared.page_count, tuple(prepared.skipped_pages))

            self._db.swap_index(nb.id, new_collection, EMBEDDING_MODEL, pages)
        except BaseException:  # includes Ctrl+C
            # Ctrl+C can land just after the swap committed, so ask SQLite which index won.
            try:
                current = self._db.get_notebook(nb.id)
                current_collection = current.collection if current is not None else None
            except Exception:
                current_collection = None
            if current_collection == new_collection:  # swap committed: drop the old one
                _try_remove(
                    "Cleanup",
                    f"old collection {nb.collection}",
                    self._vectors.delete_collection,
                    nb.collection,
                )
            elif current_collection == nb.collection:  # old index stays as it was
                _try_remove(
                    "Rollback",
                    f"new collection {new_collection}",
                    self._vectors.delete_collection,
                    new_collection,
                )
            else:  # unknown: leave both to the startup sweep
                log.warning(
                    "Reindex interrupted with unknown index state for notebook %s",
                    nb.id,
                )
            raise
        _try_remove(
            "Cleanup",
            f"old collection {nb.collection}",
            self._vectors.delete_collection,
            nb.collection,
        )
        log.info(
            "Reindexed notebook %s: %d sources, %d chunks, %.1fs",
            nb.id,
            len(sources),
            total_chunks,
            time.monotonic() - started,
        )
        return ReindexResult(
            sources=len(sources),
            chunks=total_chunks,
            skipped_pages={
                sid: skipped for sid, (_, skipped) in pages.items() if skipped
            },
        )

    # Chat
    def list_messages(self, notebook_id: str) -> list[Message]:
        self.get_notebook(notebook_id)
        return self._db.list_messages(notebook_id)

    def ask(self, notebook_id: str, question: str) -> Generator[AnswerEvent, None, None]:
        """Answer from the notebook's documents: TextDelta pieces, then AnswerSources and
        AnswerDone. The exchange is saved only once the answer is complete, just before
        AnswerSources; an error, Ctrl+C or closing the generator earlier saves nothing.

        This is a generator, so NotebookNotFound, InvalidQuestion and ReindexNeeded are
        raised on the first `next()`, not by the call itself. A cut-off reply raises
        AnswerCutOff after its text; a Fuel iX failure raises FuelixError.
        """
        started = time.monotonic()
        asked_at = datetime.now(UTC).isoformat()
        nb = self.get_notebook(notebook_id)

        if not question.strip():
            raise InvalidQuestion("The question is empty.")
        
        if nb.embedding_model != EMBEDDING_MODEL:
            raise ReindexNeeded(
                f"{nb.name} was indexed with {nb.embedding_model}; run /reindex first."
            )
        
        log.debug("Question for notebook %s: %s", nb.id, question)
        stats = _AskStats()

        try:
            yield from self._answer(nb, question, asked_at, stats)
        except BaseException as exc:
            if (
                stats.outcome == "pending"
            ):  # an exchange already saved keeps its outcome
                if isinstance(
                    exc, GeneratorExit
                ):  # the consumer stopped early; not an error
                    stats.outcome = "abandoned"
                elif isinstance(exc, AnswerCutOff):
                    stats.outcome = "cut_off"
                else:
                    stats.outcome = "failed"
            raise
        finally:
            best = "none" if stats.best is None else f"{stats.best:.3f}"
            log.info(
                "Ask in notebook %s: outcome=%s, rewrite=%s, hits=%d, best=%s, "
                "citations=%d, %.1fs",
                nb.id,
                stats.outcome,
                stats.rewrote,
                stats.hits,
                best,
                stats.citations,
                time.monotonic() - started,
            )

    def _answer(
        self, nb: Notebook, question: str, asked_at: str, stats: _AskStats
    ) -> Iterator[AnswerEvent]:
        sources = self._db.list_sources(nb.id)
        if not sources:
            yield from self._not_found(nb, question, asked_at, stats)
            return

        turns = recent_turns(self._db.list_messages(nb.id))
        standalone = self._standalone(nb, question, turns, stats)
        hits = self._retrieve_hits(nb, standalone, sources, stats)

        if not hits or hits[0].similarity < NOT_FOUND_CUTOFF:
            yield from self._not_found(nb, question, asked_at, stats)
            return

        system, messages = answer_request(question, standalone, hits, turns)
        text, final = yield from self._stream_answer(system, messages)
        answered_at = datetime.now(UTC).isoformat()
        self._check_stop(final)

        citations = parse_citations(text, hits)
        uncited = not citations and not is_not_found(text)

        if uncited:
            log.warning(
                "Answer in notebook %s cites none of its %d excerpts", nb.id, len(hits)
            )
        
        answer = self._save_exchange(
            nb,
            question,
            asked_at,
            text,
            citations,
            final.model or ANSWER_MODEL,
            answered_at,
        )

        stats.outcome = "answered"
        stats.citations = len(citations)
        yield AnswerSources(citations, uncited)
        yield AnswerDone(answer)

    def _retrieve_hits(
        self,
        nb: Notebook,
        standalone: str,
        sources: Sequence[Source],
        stats: _AskStats,
    ) -> list[ChunkHit]:
        """The top hits for the question, minus any whose source row is gone."""
        known = {src.id for src in sources}
        retrieved = self._retriever.retrieve(nb, standalone, TOP_K)
        hits = [h for h in retrieved if h.source_id in known]

        if len(hits) < len(retrieved):
            log.warning(
                "Dropped %d hits without a source row in notebook %s",
                len(retrieved) - len(hits),
                nb.id,
            )

        stats.hits = len(hits)
        stats.best = hits[0].similarity if hits else None
        return hits

    def _stream_answer(
        self, system: str, messages: list[dict]
    ) -> Generator[TextDelta, None, tuple[str, Any]]:
        """Yield the answer's text as TextDelta pieces, then return the whole text and the
        final message (`stop_reason`, `model`).

        Leaving the `with` block on any path (the end, an error, Ctrl+C, or the consumer
        closing the generator) releases the HTTP response.
        """
        parts: list[str] = []

        with self._chat.messages.stream(
            model=ANSWER_MODEL,
            max_tokens=ANSWER_MAX_TOKENS,
            system=system,
            messages=messages,
        ) as stream:
            for piece in stream.text_stream:
                parts.append(piece)
                yield TextDelta(piece)
            final = stream.get_final_message()
        return "".join(parts), final

    @staticmethod
    def _check_stop(final: Any) -> None:
        """Raise AnswerCutOff unless the answer stopped cleanly (see _CLEAN_STOPS)."""
        if final.stop_reason == "max_tokens":
            raise AnswerCutOff("The answer was cut off because it was too long.")
        if final.stop_reason not in _CLEAN_STOPS:
            raise AnswerCutOff(
                f"The answer stopped early (stop reason: {final.stop_reason})."
            )

    def _standalone(
        self, nb: Notebook, question: str, turns: Sequence[Turn], stats: _AskStats
    ) -> str:
        """The question rewritten to stand alone; the question itself when there are no turns."""
        if not turns:
            return question
        
        system, messages = rewrite_request(question, turns)
        stats.rewrote = True

        reply = self._chat.messages.create(
            model=REWRITE_MODEL,
            max_tokens=REWRITE_MAX_TOKENS,
            system=system,
            messages=messages,
        )

        standalone = text_of(reply).strip()
        if reply.stop_reason == "max_tokens" or not standalone:
            log.warning(
                "Question rewrite in notebook %s unusable (stop reason %s, %d chars); "
                "using the question as asked",
                nb.id,
                reply.stop_reason,
                len(standalone),
            )
            return question
        log.debug("Standalone question for notebook %s: %s", nb.id, standalone)
        return standalone

    def _not_found(
        self, nb: Notebook, question: str, asked_at: str, stats: _AskStats
    ) -> Iterator[AnswerEvent]:
        yield TextDelta(NOT_FOUND_REPLY)

        answer = self._save_exchange(
            nb,
            question,
            asked_at,
            NOT_FOUND_REPLY,
            (),
            None,
            datetime.now(UTC).isoformat(),
        )

        stats.outcome = "not_found"
        yield AnswerSources((), False)
        yield AnswerDone(answer)

    def _save_exchange(
        self,
        nb: Notebook,
        question: str,
        asked_at: str,
        text: str,
        citations: tuple[Citation, ...],
        model: str | None,
        answered_at: str,
    ) -> Message:
        user = Message(uuid4().hex, nb.id, "user", question, None, None, asked_at)
        answer = Message(
            uuid4().hex, nb.id, "assistant", text, citations, model, answered_at
        )
        
        self._db.insert_exchange(user, answer)
        return answer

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


def _build_chunks(source_id: str, filename: str, prepared: Prepared) -> list[Chunk]:
    """Chunk ids are `<source_id>:<n>`; metadata is source, file name and page range."""
    return [
        Chunk(
            f"{source_id}:{n}",
            c.text,
            vec,
            source_id,
            filename,
            c.page_start,
            c.page_end,
        )
        for n, (c, vec) in enumerate(
            zip(prepared.chunks, prepared.vectors, strict=True)
        )
    ]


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
