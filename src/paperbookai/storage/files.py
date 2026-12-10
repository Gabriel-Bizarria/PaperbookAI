"""PDF copies at <root>/<notebook_id>/<source_id>.pdf, written atomically.

The listing helpers only ever report names in the app's own formats (uuid4 hex
ids), so the startup sweep never touches files a user put in the folder.
"""

import os
import re
import shutil
from pathlib import Path

_SUFFIX = ".pdf"
_TEMP_SUFFIX = ".pdf.tmp"
_ID = re.compile(r"[0-9a-f]{32}")
_PDF_NAME = re.compile(r"([0-9a-f]{32})\.pdf")
_TEMP_NAME = re.compile(r"\.[0-9a-f]{32}\.pdf\.tmp")


class PdfStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, notebook_id: str, source_id: str) -> Path:
        return self.root / notebook_id / f"{source_id}{_SUFFIX}"

    def save(self, notebook_id: str, source_id: str, data: bytes) -> Path:
        for value in (notebook_id, source_id):
            if not _ID.fullmatch(value):
                raise ValueError(f"Not a valid id: {value!r}")
            
        final = self.path(notebook_id, source_id)
        final.parent.mkdir(parents=True, exist_ok=True)

        tmp = final.parent / f".{source_id}{_TEMP_SUFFIX}"

        try:
            tmp.write_bytes(data)
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return final

    def delete_pdf(self, notebook_id: str, source_id: str) -> None:
        self.path(notebook_id, source_id).unlink(missing_ok=True)

    def delete_notebook(self, notebook_id: str) -> None:
        if not _ID.fullmatch(notebook_id):
            raise ValueError(f"Not a notebook id: {notebook_id!r}")
        try:
            shutil.rmtree(self.root / notebook_id)
        except FileNotFoundError:
            pass  # already gone; any other failure is the caller's to log

    def notebook_ids(self) -> set[str]:
        if not self.root.is_dir():
            return set()
        return {p.name for p in self.root.iterdir() if p.is_dir() and _ID.fullmatch(p.name)}

    def pdf_ids(self, notebook_id: str) -> set[str]:
        folder = self.root / notebook_id

        if not folder.is_dir():
            return set()
        
        return {
            m.group(1)
            for p in folder.iterdir()
            if p.is_file() and (m := _PDF_NAME.fullmatch(p.name))
        }

    def temp_files(self) -> list[Path]:
        return [
            p
            for notebook_id in self.notebook_ids()
            for p in (self.root / notebook_id).iterdir()
            if p.is_file() and _TEMP_NAME.fullmatch(p.name)
        ]
