"""SQLite access: versioned schema, notebooks, sources and messages."""

import json
import re
import sqlite3
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from unicodedata import normalize

from paperbookai.errors import DuplicateNotebookName, StorageError
from paperbookai.models import Citation, Message, Notebook, Source

_MIGRATION_NAME = re.compile(r"V(\d+)__.+\.sql")


def name_key(name: str) -> str:
    """Return the form of a notebook name used to compare names."""
    return normalize("NFC", normalize("NFC", name.strip()).casefold())


def _migrations() -> list[tuple[int, str]]:
    found = []
    for entry in (resources.files("paperbookai.storage") / "migrations").iterdir():
        match = _MIGRATION_NAME.fullmatch(entry.name)
        if match:
            found.append((int(match.group(1)), entry.read_text(encoding="utf-8")))
    return sorted(found)


def _citations_to_json(citations: tuple[Citation, ...] | None) -> str | None:
    if citations is None:
        return None
    return json.dumps(
        [
            {
                "source_id": c.source_id,
                "filename": c.filename,
                "page_start": c.page_start,
                "page_end": c.page_end,
                "number": c.number,
            }
            for c in citations
        ]
    )


def _citations_from_json(raw: str | None) -> tuple[Citation, ...] | None:
    if raw is None:
        return None
    return tuple(Citation(**item) for item in json.loads(raw))


class Database:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    @classmethod
    def open(cls, path: Path) -> "Database":
        """Connect and migrate. Any SQLite failure becomes a StorageError naming the file."""
        try:
            conn = sqlite3.connect(path, isolation_level=None)
        except sqlite3.Error as exc:
            raise StorageError(f"Cannot open database {path}: {exc}") from exc
        
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")

            db = cls(conn)
            db._migrate()
        except sqlite3.Error as exc:
            conn.close()
            raise StorageError(f"Cannot use database {path}: {exc}") from exc
        except BaseException:
            conn.close()
            raise

        return db

    def close(self) -> None:
        self._conn.close()

    def schema_version(self) -> int:
        return self._conn.execute("PRAGMA user_version").fetchone()[0]

    def _migrate(self) -> None:
        migrations = _migrations()
        newest = migrations[-1][0] if migrations else 0
        current = self.schema_version()

        if current > newest:
            raise StorageError(
                f"The database is at schema version {current}, but this build only "
                f"knows up to version {newest}. Upgrade PaperbookAI."
            )
        for number, sql in migrations:
            if number <= current:
                continue
            try:
                self._conn.executescript(
                    f"BEGIN;\n{sql}\nPRAGMA user_version = {number};\nCOMMIT;"
                )
            except sqlite3.Error:
                if self._conn.in_transaction:
                    self._conn.execute("ROLLBACK")
                raise

    # Notebooks
    def insert_notebook(self, nb: Notebook) -> None:
        try:
            self._conn.execute(
                "INSERT INTO notebook (id, name, name_key, embedding_model, collection,"
                " created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (nb.id, nb.name, name_key(nb.name), nb.embedding_model,
                 nb.collection, nb.created_at),
            )
        except sqlite3.IntegrityError as exc:
            if "notebook.name_key" in str(exc):
                raise DuplicateNotebookName(nb.name) from exc
            raise

    def list_notebooks(self) -> list[Notebook]:
        rows = self._conn.execute(
            "SELECT id, name, embedding_model, collection, created_at FROM notebook"
            " ORDER BY created_at, rowid"
        ).fetchall()
        return [Notebook(*row) for row in rows]

    def get_notebook(self, id: str) -> Notebook | None:
        row = self._conn.execute(
            "SELECT id, name, embedding_model, collection, created_at FROM notebook"
            " WHERE id = ?",
            (id,),
        ).fetchone()
        return Notebook(*row) if row else None

    def delete_notebook(self, id: str) -> bool:
        return self._conn.execute("DELETE FROM notebook WHERE id = ?", (id,)).rowcount > 0

    # Sources
    def insert_source(self, src: Source) -> None:
        self._conn.execute(
            "INSERT INTO source (id, notebook_id, kind, filename, sha256, pages,"
            " skipped_pages, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (src.id, src.notebook_id, src.kind, src.filename, src.sha256, src.pages,
             json.dumps(list(src.skipped_pages)), src.created_at),
        )

    @staticmethod
    def _source(row: tuple) -> Source:
        return Source(
            row[0], row[1], row[2], row[3], row[4], row[5], tuple(json.loads(row[6])), row[7]
        )

    _SOURCE_COLUMNS = (
        "id, notebook_id, kind, filename, sha256, pages, skipped_pages, created_at"
    )

    def list_sources(self, notebook_id: str) -> list[Source]:
        rows = self._conn.execute(
            f"SELECT {self._SOURCE_COLUMNS} FROM source WHERE notebook_id = ?"
            " ORDER BY created_at, rowid",
            (notebook_id,),
        ).fetchall()
        return [self._source(row) for row in rows]

    def get_source(self, id: str) -> Source | None:
        row = self._conn.execute(
            f"SELECT {self._SOURCE_COLUMNS} FROM source WHERE id = ?", (id,)
        ).fetchone()
        return self._source(row) if row else None

    def find_source_by_sha256(self, notebook_id: str, sha256: str) -> Source | None:
        row = self._conn.execute(
            f"SELECT {self._SOURCE_COLUMNS} FROM source WHERE notebook_id = ? AND sha256 = ?",
            (notebook_id, sha256),
        ).fetchone()
        
        return self._source(row) if row else None

    def swap_index(
        self,
        notebook_id: str,
        collection: str,
        embedding_model: str,
        sources: Mapping[str, tuple[int, tuple[int, ...]]],
    ) -> None:
        """Point a notebook at a new collection and model, and update its sources, atomically."""
        self._conn.execute("BEGIN")

        try:
            cur = self._conn.execute(
                "UPDATE notebook SET collection = ?, embedding_model = ? WHERE id = ?",
                (collection, embedding_model, notebook_id),
            )

            if cur.rowcount != 1:
                raise StorageError(f"Unknown notebook {notebook_id} in index swap.")
            
            for source_id, (pages, skipped) in sources.items():
                cur = self._conn.execute(
                    "UPDATE source SET pages = ?, skipped_pages = ?"
                    " WHERE id = ? AND notebook_id = ?",
                    (pages, json.dumps(list(skipped)), source_id, notebook_id),
                )
                if cur.rowcount != 1:
                    raise StorageError(f"Unknown source {source_id} in index swap.")
                
            self._conn.execute("COMMIT")

        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def delete_source(self, id: str) -> bool:
        return self._conn.execute("DELETE FROM source WHERE id = ?", (id,)).rowcount > 0

    # Messages
    def insert_message(self, msg: Message) -> None:
        self._conn.execute(
            "INSERT INTO message (id, notebook_id, role, text, citations, model,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (msg.id, msg.notebook_id, msg.role, msg.text,
             _citations_to_json(msg.citations), msg.model, msg.created_at),
        )

    def insert_exchange(self, question: Message, answer: Message) -> None:
        """Save a question and its answer together, or neither."""
        self._conn.execute("BEGIN")
        
        try:
            self.insert_message(question)
            self.insert_message(answer)
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def list_messages(self, notebook_id: str) -> list[Message]:
        rows = self._conn.execute(
            "SELECT id, notebook_id, role, text, citations, model, created_at"
            " FROM message WHERE notebook_id = ? ORDER BY created_at, rowid",
            (notebook_id,),
        ).fetchall()

        return [
            Message(r[0], r[1], r[2], r[3], _citations_from_json(r[4]), r[5], r[6])
            for r in rows
        ]

    # Sweep helpers
    def notebook_ids(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT id FROM notebook")}

    def collections(self) -> set[str]:
        return {r[0] for r in self._conn.execute("SELECT collection FROM notebook")}

    def source_ids(self, notebook_id: str) -> set[str]:
        rows = self._conn.execute(
            "SELECT id FROM source WHERE notebook_id = ?", (notebook_id,)
        )
        return {r[0] for r in rows}
