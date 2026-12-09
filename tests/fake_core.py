"""In-memory stand-ins for the core library and the prompts, used by the UI tests."""

from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from paperbookai.models import (
    AddResult,
    AnswerEvent,
    Citation,
    IngestStage,
    Message,
    Notebook,
    ReindexProgress,
    ReindexResult,
    Source,
)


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


def make_citation(n: int, filename: str = "a.pdf", start: int = 1, end: int = 1) -> Citation:
    return Citation(
        source_id=f"src-{filename}",
        filename=filename,
        page_start=start,
        page_end=end,
        number=n,
    )


class ScriptedAnswer:
    """What `FakeCore.ask` returns: yields the script, then stops."""

    def __init__(self, core: "FakeCore", notebook_id: str, question: str, script: list) -> None:
        self._core = core
        self._notebook_id = notebook_id
        self._question = question
        self._script = list(script)
        self._text = ""
        self.closed = False

    def __iter__(self) -> "ScriptedAnswer":
        return self

    def __next__(self) -> AnswerEvent:
        while True:
            if self.closed or not self._script:
                raise StopIteration
            item = self._script.pop(0)
            if isinstance(item, BaseException):
                raise item
            if item == "save":
                self._save()
                continue
            text = getattr(item, "text", None)
            if isinstance(text, str):
                self._text += text
            return item

    def _save(self) -> None:
        messages = self._core.messages.setdefault(self._notebook_id, [])
        now = "2026-12-07T10:00:00+00:00"
        messages.append(
            Message(uuid4().hex, self._notebook_id, "user", self._question, None, None, now)
        )
        messages.append(
            Message(uuid4().hex, self._notebook_id, "assistant", self._text, None, None, now)
        )

    def close(self) -> None:
        self.closed = True


class FakeCore:
    """Records calls; `raises` maps a method name to the error it raises."""

    def __init__(
        self,
        notebooks: list[Notebook] | None = None,
        sources: dict[str, list[Source]] | None = None,
        messages: dict[str, list[Message]] | None = None,
    ) -> None:
        self.notebooks = list(notebooks or [])
        self.sources = dict(sources or {})
        self.messages = dict(messages or {})
        self.ask_script: list = []
        self.add_result: AddResult | None = None
        self.reindex_result: ReindexResult | None = None
        self.add_stages: list[IngestStage] = []
        self.reindex_steps: list[ReindexProgress] = []
        self.last_answer: ScriptedAnswer | None = None
        self.raises: dict[str, BaseException] = {}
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
        self.sources.pop(notebook_id, None)
        self.messages.pop(notebook_id, None)

    def list_sources(self, notebook_id: str) -> list[Source]:
        self._record("list_sources", notebook_id)
        return list(self.sources.get(notebook_id, []))

    def remove_source(self, source_id: str) -> None:
        self._record("remove_source", source_id)
        for nb_id, items in self.sources.items():
            self.sources[nb_id] = [s for s in items if s.id != source_id]

    def add_pdf(
        self,
        notebook_id: str,
        path: Path,
        progress: Callable[[IngestStage], None] | None = None,
    ) -> AddResult:
        self._record("add_pdf", notebook_id, path)
        if progress is not None:
            for stage in self.add_stages:
                progress(stage)
        if self.add_result is not None:
            result = self.add_result
        else:
            source = make_source(notebook_id, Path(path).name)
            result = AddResult(source=source, skipped_pages=())
        self.sources.setdefault(notebook_id, []).append(result.source)
        return result

    def reindex(
        self,
        notebook_id: str,
        progress: Callable[[ReindexProgress], None] | None = None,
    ) -> ReindexResult:
        self._record("reindex", notebook_id)
        if progress is not None:
            for step in self.reindex_steps:
                progress(step)
        if self.reindex_result is not None:
            return self.reindex_result
        return ReindexResult(sources=0, chunks=0, skipped_pages={})

    def list_messages(self, notebook_id: str) -> list[Message]:
        self._record("list_messages", notebook_id)
        return list(self.messages.get(notebook_id, []))

    def ask(self, notebook_id: str, question: str) -> ScriptedAnswer:
        self._record("ask", notebook_id, question)
        answer = ScriptedAnswer(self, notebook_id, question, self.ask_script)
        self.last_answer = answer
        return answer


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
