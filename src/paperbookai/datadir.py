"""Layout of the per-user data folder."""

from dataclasses import dataclass
from pathlib import Path

from paperbookai.errors import StorageError


@dataclass(frozen=True)
class DataLayout:
    root: Path

    @property
    def db_path(self) -> Path:
        return self.root / "paperbook.db"

    @property
    def chroma_dir(self) -> Path:
        return self.root / "chroma"

    @property
    def files_dir(self) -> Path:
        return self.root / "files"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def log_file(self) -> Path:
        return self.logs_dir / "app.log"

    @property
    def lock_path(self) -> Path:
        return self.root / ".lock"

    def ensure(self) -> None:
        """Create the data folder (private) and its subfolders."""
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            for sub in (self.logs_dir, self.files_dir, self.chroma_dir):
                sub.mkdir(exist_ok=True)
        except OSError as exc:
            raise StorageError(f"Cannot create data folder {self.root}: {exc}") from exc
