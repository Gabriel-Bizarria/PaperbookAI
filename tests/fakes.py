"""Test doubles shared across tests."""

import hashlib
from dataclasses import dataclass, field
from types import SimpleNamespace

from paperbookai.llm import EmbeddingResult, FuelixError


class FakeEmbedder:
    """Deterministic embedder: vectors come from a hash of each text."""

    def __init__(
        self,
        dims: int = 8,
        *,
        fail_on_call: int | None = None,
        error: BaseException | None = None,
        reported_model: str | None = None,
    ) -> None:
        self.dims = dims
        self.fail_on_call = fail_on_call
        self.error = error
        self.reported_model = reported_model
        self.calls: list[tuple[str, list[str]]] = []

    def vector_for(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [(digest[i % len(digest)] + 1) / 256 for i in range(self.dims)]

    def embed(self, model: str, inputs: list[str]) -> EmbeddingResult:
        self.calls.append((model, list(inputs)))
        if self.fail_on_call == len(self.calls):
            raise self.error or FuelixError("fake failure")
        return EmbeddingResult(
            vectors=[self.vector_for(text) for text in inputs],
            model=self.reported_model or model,
            usage={},
        )


@dataclass(frozen=True)
class StreamText:
    """A script item: one text delta."""

    text: str


@dataclass(frozen=True)
class StreamEnd:
    """A script item: the final message (model and stop reason)."""

    model: str
    usage: dict = field(default_factory=dict)
    stop_reason: str | None = None
    tool_uses: tuple = ()  # (id, name, input) for each tool_use block


def _reply(
    text: str, model: str, stop_reason: str | None, tool_uses: tuple = ()
) -> SimpleNamespace:
    """Shaped like an Anthropic SDK Message: content blocks, model, stop_reason, usage."""
    content = [SimpleNamespace(type="text", text=text)] if text else []
    content += [
        SimpleNamespace(type="tool_use", id=i, name=name, input=args)
        for i, name, args in tool_uses
    ]
    return SimpleNamespace(
        content=content, model=model, stop_reason=stop_reason, usage=SimpleNamespace(),
    )


def stream_script(
    *pieces: str,
    stop_reason: str = "end_turn",
    model: str = "claude-sonnet-5-5",
    tool_uses: tuple = (),
) -> list:
    end = StreamEnd(model=model, stop_reason=stop_reason, tool_uses=tool_uses)
    return [*(StreamText(p) for p in pieces), end]


def search_script(*queries: str, pieces: tuple = (), tool_id: str = "tu") -> list:
    """A reply that calls `search_notebook` once for each query, then stops for the results."""
    uses = tuple((f"{tool_id}{n}", "search_notebook", {"query": q}) for n, q in enumerate(queries, 1))
    return stream_script(*pieces, stop_reason="tool_use", tool_uses=uses)


def _call(kwargs: dict) -> tuple[str, list[dict], int, str | None]:
    # A copy, because the ask loop appends to its own list after each call.
    return kwargs["model"], list(kwargs["messages"]), kwargs["max_tokens"], kwargs.get("system")


class FakeChat:
    """Scripted chat client shaped like the Anthropic SDK's `client.messages`.

    `messages.stream` pops scripts. An exception in a script is raised when reached, from
    inside `text_stream`. The ask flow makes no one-shot calls, so `messages.create` fails.
    """

    def __init__(self, streams: list[list] | None = None) -> None:
        self.streams = list(streams or [])
        self.message_calls: list[tuple[str, list[dict], int, str | None]] = []
        self.stream_calls: list[tuple[str, list[dict], int, str | None]] = []
        self.stream_tools: list[list[dict] | None] = []  # the `tools` of each stream call
        self.stream_choices: list[dict | None] = []  # the `tool_choice` of each stream call
        self.closed_streams = 0
        self.messages = self

    def create(self, **kwargs) -> SimpleNamespace:
        self.message_calls.append(_call(kwargs))
        raise AssertionError("the ask flow must not make one-shot calls")

    def stream(self, **kwargs) -> "_FakeStream":
        self.stream_calls.append(_call(kwargs))
        self.stream_tools.append(kwargs.get("tools"))
        self.stream_choices.append(kwargs.get("tool_choice"))
        return _FakeStream(self.streams.pop(0), self)


class _FakeStream:
    """Like what `FuelixLLM.messages.stream()` yields: a context manager with `text_stream`
    and `get_final_message()`.

    Only leaving the `with` block (`__exit__`) counts in `closed_streams`, so a caller that
    never enters or leaves the block fails the close tests.
    """

    def __init__(self, script: list, chat: FakeChat) -> None:
        self._script = script
        self._chat = chat
        self._final: SimpleNamespace | None = None
        self._texts: list[str] = []
        self.text_stream = self._play()

    def __enter__(self) -> "_FakeStream":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._chat.closed_streams += 1
        self.text_stream.close()

    def _play(self):
        for item in self._script:
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, StreamEnd):
                self._final = _reply(
                    "".join(self._texts), item.model, item.stop_reason, item.tool_uses
                )
                return
            self._texts.append(item.text)
            yield item.text
        # No StreamEnd: like FuelixLLM when a stream ends before message_stop.
        raise FuelixError("The answer was cut off (ended before message_stop).")

    def get_final_message(self) -> SimpleNamespace:
        for _ in self.text_stream:  # like until_done(): read what is left
            pass
        assert self._final is not None
        return self._final
