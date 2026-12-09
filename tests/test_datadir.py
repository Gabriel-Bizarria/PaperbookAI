import stat

import pytest

from paperbookai.datadir import DataLayout
from paperbookai.errors import StorageError


def test_ensure_creates_private_folder_and_subfolders(tmp_path):
    DataLayout(tmp_path / "pb").ensure()
    assert stat.S_IMODE((tmp_path / "pb").stat().st_mode) == 0o700
    for sub in ("logs", "files", "chroma"):
        assert (tmp_path / "pb" / sub).is_dir()


def test_layout_paths(tmp_path):
    lay = DataLayout(tmp_path)
    assert lay.db_path == tmp_path / "paperbook.db"
    assert lay.lock_path == tmp_path / ".lock"
    assert lay.log_file == tmp_path / "logs" / "app.log"


def test_ensure_on_a_file_raises_storage_error(tmp_path):
    f = tmp_path / "not-a-dir"
    f.write_text("x")
    with pytest.raises(StorageError, match="not-a-dir"):
        DataLayout(f).ensure()
