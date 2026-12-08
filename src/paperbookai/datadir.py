"""Layout of the per-user data folder."""

from dataclasses import dataclass
from pathlib import Path

from paperbookai.errors import StorageError


@dataclass(frozen=True)
class DataLayout:
    root: Path

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def log_file(self) -> Path:
        return self.logs_dir / "app.log"

    def ensure(self) -> None:
        """Create the data folder (private) and its subfolders."""
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.logs_dir.mkdir(exist_ok=True)
        except OSError as exc:
            raise StorageError(f"Cannot create data folder {self.root}: {exc}") from exc
