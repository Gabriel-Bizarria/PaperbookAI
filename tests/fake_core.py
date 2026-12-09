"""In-memory stand-ins for the core library and the prompts, used by the UI tests."""

from uuid import uuid4

from paperbookai.models import Notebook, Source


def make_notebook(name: str, id: str | None = None) -> Notebook:
    nb_id = id or uuid4().hex
    return Notebook(
        id=nb_id,
        name=name,
        embedding_model="text-embedding-3-large",
        collection=f"c-{nb_id}",
        created_at="2026-12-07T10:00:00+00:00",
    )


def make_source(
    notebook_id: str,
    filename: str,
    pages: int = 3,
    skipped: tuple[int, ...] = (),
    created_at: str = "2026-12-07T10:00:00+00:00",
) -> Source:
    return Source(
        id=uuid4().hex,
        notebook_id=notebook_id,
        kind="pdf",
        filename=filename,
        sha256=uuid4().hex,
        pages=pages,
        skipped_pages=tuple(skipped),
        created_at=created_at,
    )


class FakeCore:
    """Records calls; `raises` maps a method name to the error it raises."""

    def __init__(
        self,
        notebooks: list[Notebook] | None = None,
        sources: dict[str, list[Source]] | None = None,
    ) -> None:
        self.notebooks = list(notebooks or [])
        self.sources = dict(sources or {})
        self.raises: dict[str, Exception] = {}
        self.calls: list[tuple] = []

    def _record(self, name: str, *args: object) -> None:
        self.calls.append((name, *args))
        if name in self.raises:
            raise self.raises[name]

    def list_notebooks(self) -> list[Notebook]:
        self._record("list_notebooks")
        return list(self.notebooks)

    def create_notebook(self, name: str) -> Notebook:
        self._record("create_notebook", name)
        nb = make_notebook(name)
        self.notebooks.append(nb)
        return nb

    def delete_notebook(self, notebook_id: str) -> None:
        self._record("delete_notebook", notebook_id)
        self.notebooks = [nb for nb in self.notebooks if nb.id != notebook_id]

    def list_sources(self, notebook_id: str) -> list[Source]:
        self._record("list_sources", notebook_id)
        return list(self.sources.get(notebook_id, []))


class ScriptedPrompts:
    def __init__(
        self,
        select: list | None = None,
        text: list | None = None,
        confirm: list | None = None,
    ) -> None:
        self._queues = {
            "select": list(select or []),
            "text": list(text or []),
            "confirm": list(confirm or []),
        }
        self.asked: list[tuple] = []

    def _pop(self, kind: str, message: str, choices: object = None):
        self.asked.append((kind, message, choices))
        return self._queues[kind].pop(0)

    def select(self, message: str, choices: list[tuple[str, object]]) -> object | None:
        return self._pop("select", message, choices)

    def text(self, message: str) -> str | None:
        return self._pop("text", message)

    def confirm(self, message: str) -> bool:
        return self._pop("confirm", message)
