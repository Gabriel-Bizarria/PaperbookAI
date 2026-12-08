"""FuelixLLM against mock transports: auth, text blocks, streaming, retries, batching, errors, logs."""

import json
import logging
import os
from pathlib import Path

import httpx2
import pytest

import paperbookai.llm as llm_module
from paperbookai.config import FuelixConfig
from paperbookai.llm import FuelixError, FuelixLLM, plan_batches, text_of

FIXTURE = (Path(__file__).parent / "data" / "fuelix_stream.sse").read_text()
FIXTURE_TEXT = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10"
MSG = [{"role": "user", "content": "hello"}]
KEY = "secret-123"
LOGGER = "paperbookai.fuelix"


@pytest.fixture(autouse=True)
def key_never_logged(caplog):
    """Every test here runs with all loggers at DEBUG; none of them may log the key."""
    caplog.set_level(logging.DEBUG)
    yield
    assert all(KEY not in r.getMessage() for r in caplog.records)


def make_llm(respond):
    """A FuelixLLM whose both SDK clients answer through `respond`. Records requests and sleeps."""
    seen: list[httpx2.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return respond(request)

    cfg = FuelixConfig(api_key=KEY, base_url="https://fx.test")
    llm = FuelixLLM(
        cfg,
        anthropic_http=httpx2.Client(transport=httpx2.MockTransport(handler)),
        openai_http=httpx2.Client(transport=httpx2.MockTransport(handler)),
        sleep=sleeps.append,
    )
    # The SDKs' own retries (create, embeddings) must not wait in tests either.
    for sdk in (llm._anthropic, llm._openai):
        sdk._calculate_retry_timeout = lambda *a, **k: 0  # type: ignore[method-assign]
    return llm, seen, sleeps


def message_body(content, stop_reason="end_turn"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": content, "stop_reason": stop_reason,
            "usage": {"input_tokens": 3, "output_tokens": 1}}


def sse(data: dict, event: str) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def sse_response(text, status=200, headers=None):
    return httpx2.Response(status, content=text.encode(),
                           headers={"content-type": "text/event-stream", **(headers or {})})


OVERLOADED = sse({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
                 "error")
START = FIXTURE.split("event: content_block_start")[0]
NO_STOP = FIXTURE.split("event: message_stop")[0]
# Up to and including the first text delta.
FIRST_TEXT = "event: content_block_delta".join(FIXTURE.split("event: content_block_delta")[:2])


class BreakingStream(httpx2.SyncByteStream):
    """Yields the chunks, then drops the connection."""

    def __init__(self, chunks):
        self.chunks = chunks

    def __iter__(self):
        yield from (c.encode() for c in self.chunks)
        raise httpx2.ReadError("dropped")


class RecordingStream(httpx2.SyncByteStream):
    """The recorded stream, one line at a time; remembers whether it was closed."""

    def __init__(self, text):
        self.text = text
        self.closed = False

    def __iter__(self):
        for line in self.text.splitlines(keepends=True):
            yield line.encode()

    def close(self):
        self.closed = True


def replies(*responses):
    """A respond function giving these responses in turn."""
    queue = iter(responses)
    return lambda request: next(queue)


def stream_all(llm):
    """The caller's side of a stream: every text piece, then the final message."""
    with llm.messages.stream(model="claude-haiku-5-5", max_tokens=64, messages=MSG) as s:
        pieces = list(s.text_stream)
        return pieces, s.get_final_message()


def info_lines(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == LOGGER and r.levelno == logging.INFO]


def warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if r.name == LOGGER and r.levelno == logging.WARNING]


def test_create_sends_bearer_and_logs_one_line(caplog):
    content = [{"type": "thinking", "thinking": "", "signature": ""},
               {"type": "text", "text": "hi"}]
    llm, seen, _ = make_llm(lambda r: httpx2.Response(200, json=message_body(content),
                                                      headers={"x-request-id": "req-9"}))
    reply = llm.messages.create(model="claude-haiku-5-5", max_tokens=50, messages=MSG,
                                system="be brief")
    req = seen[0]
    assert str(req.url) == "https://fx.test/v1/messages"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    assert "x-api-key" not in req.headers
    assert json.loads(req.content)["system"] == "be brief"
    assert text_of(reply) == "hi" and reply.stop_reason == "end_turn"
    [line] = info_lines(caplog)
    assert "model=claude-haiku-5-5" in line and "request_id=req-9" in line
    assert "output_tokens=1" in line and "attempts=1" in line and "hello" not in line


def test_env_keys_are_ignored(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "wrong")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "wrong")
    monkeypatch.setenv("OPENAI_API_KEY", "wrong")

    def respond(request):
        if request.url.path == "/v1/embeddings":
            return embed_echo(request)
        if json.loads(request.content).get("stream"):
            return sse_response(FIXTURE)
        return httpx2.Response(200, json=message_body([{"type": "text", "text": "ok"}]))

    llm, seen, _ = make_llm(respond)
    llm.messages.create(model="claude-haiku-5-5", max_tokens=5, messages=MSG)
    stream_all(llm)
    llm.embed("text-embedding-3-large", ["1"])
    assert len(seen) == 3
    for req in seen:
        assert req.headers["authorization"] == f"Bearer {KEY}"
        assert "x-api-key" not in req.headers


def test_sdk_env_vars_never_reach_fuelix(monkeypatch):
    """SDK env vars that add headers or move the host are hidden while the clients are built."""
    sdk_env = {
        "ANTHROPIC_CUSTOM_HEADERS": "Authorization: Bearer OTHER\nX-Extra-Anthropic: yes",
        "OPENAI_CUSTOM_HEADERS": "Authorization: Bearer OTHER\nX-Extra-OpenAI: yes",
        "OPENAI_ORG_ID": "org-other",
        "OPENAI_PROJECT_ID": "proj-other",
        "ANTHROPIC_BASE_URL": "https://anthropic.other.test",
        "OPENAI_BASE_URL": "https://openai.other.test/v1",
    }
    for name, value in sdk_env.items():
        monkeypatch.setenv(name, value)

    def respond(request):
        if request.url.path == "/v1/embeddings":
            return embed_echo(request)
        if json.loads(request.content).get("stream"):
            return sse_response(FIXTURE)
        return httpx2.Response(200, json=message_body([{"type": "text", "text": "ok"}]))

    before = dict(os.environ)
    llm, seen, _ = make_llm(respond)
    assert dict(os.environ) == before
    llm.messages.create(model="claude-haiku-5-5", max_tokens=5, messages=MSG)
    stream_all(llm)
    llm.embed("text-embedding-3-large", ["1"])
    assert [req.url.path for req in seen] == ["/v1/messages", "/v1/messages", "/v1/embeddings"]
    for req in seen:
        assert req.url.host == "fx.test"
        assert req.headers.get_list("authorization") == [f"Bearer {KEY}"]
        names = {name.lower() for name in req.headers}
        assert not names & {"x-extra-anthropic", "x-extra-openai", "openai-organization",
                            "openai-project", "x-api-key"}


def test_sdk_env_hidden_restores_on_error(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-A: 1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-other")
    before = dict(os.environ)
    with pytest.raises(RuntimeError):
        with llm_module._sdk_env_hidden():
            assert not [n for n in os.environ if n.startswith(("ANTHROPIC_", "OPENAI_"))]
            raise RuntimeError("boom")
    assert dict(os.environ) == before


def test_stream_reads_text_and_final_stop_reason(caplog):
    llm, seen, sleeps = make_llm(lambda r: sse_response(FIXTURE))
    pieces, final = stream_all(llm)
    assert len(pieces) == 3 and "".join(pieces) == FIXTURE_TEXT
    assert final.stop_reason == "end_turn" and final.model == "claude-haiku-5-5"
    assert json.loads(seen[0].content)["stream"] is True
    [line] = info_lines(caplog)
    assert "output_tokens=21" in line and "attempts=1" in line and "first_text=" in line
    assert sleeps == [] and warnings(caplog) == []


def test_stream_retries_overloaded_before_first_text(caplog):
    llm, seen, sleeps = make_llm(replies(sse_response(OVERLOADED), sse_response(FIXTURE)))
    pieces, final = stream_all(llm)
    assert "".join(pieces) == FIXTURE_TEXT and final.stop_reason == "end_turn"
    assert len(seen) == 2 and sleeps == [0.5]
    [warning] = warnings(caplog)
    assert "overloaded_error" in warning and "0.5s" in warning
    [line] = info_lines(caplog)
    assert "attempts=2" in line


def test_stream_retries_rate_limit_event_before_first_text():
    limited = sse({"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}},
                  "error")
    llm, seen, sleeps = make_llm(replies(sse_response(limited), sse_response(FIXTURE)))
    pieces, _ = stream_all(llm)
    assert "".join(pieces) == FIXTURE_TEXT
    assert len(seen) == 2 and sleeps == [0.5]


def test_stream_retries_5xx_and_honours_retry_after_cap():
    busy = httpx2.Response(503, json={"error": {"type": "api_error", "message": "busy"}},
                           headers={"retry-after": "30"})
    llm, seen, sleeps = make_llm(replies(busy, sse_response(FIXTURE)))
    pieces, _ = stream_all(llm)
    assert "".join(pieces) == FIXTURE_TEXT
    assert len(seen) == 2 and sleeps == [10.0]


def test_stream_gives_up_after_three_retries(caplog):
    llm, seen, sleeps = make_llm(lambda r: sse_response(OVERLOADED))
    with pytest.raises(FuelixError, match="after 4 attempts") as info:
        stream_all(llm)
    assert info.value.error_type == "overloaded_error"
    assert len(seen) == 4 and sleeps == [0.5, 1.0, 2.0]
    assert len(warnings(caplog)) == 3 and info_lines(caplog) == []


@pytest.mark.parametrize("ending", ["dropped", "no message_stop"])
def test_stream_never_retries_after_text(ending):
    if ending == "dropped":
        llm, seen, sleeps = make_llm(
            lambda r: httpx2.Response(200, stream=BreakingStream([FIRST_TEXT]),
                                      headers={"content-type": "text/event-stream"}))
    else:
        llm, seen, sleeps = make_llm(lambda r: sse_response(NO_STOP))
    pieces = []
    with pytest.raises(FuelixError, match="cut off"):
        with llm.messages.stream(model="claude-haiku-5-5", max_tokens=64, messages=MSG) as s:
            for piece in s.text_stream:
                pieces.append(piece)
    assert pieces[0] == "1\n2\n3\n4"
    assert len(seen) == 1 and sleeps == []


def test_stream_cut_before_message_stop_is_retried(caplog):
    llm, seen, sleeps = make_llm(replies(sse_response(START), sse_response(FIXTURE)))
    pieces, final = stream_all(llm)
    assert "".join(pieces) == FIXTURE_TEXT and final.stop_reason == "end_turn"
    assert len(seen) == 2 and sleeps == [0.5]
    assert len(warnings(caplog)) == 1


def test_stream_with_no_text_but_a_clean_stop_is_not_retried():
    empty = START + sse({"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                         "usage": {"output_tokens": 0}}, "message_delta") + \
        sse({"type": "message_stop"}, "message_stop")
    llm, seen, sleeps = make_llm(lambda r: sse_response(empty))
    pieces, final = stream_all(llm)
    assert pieces == [] and final.stop_reason == "end_turn"
    assert len(seen) == 1 and sleeps == []


def test_stream_closes_the_response_when_left_early():
    streams: list[RecordingStream] = []

    def respond(request):
        streams.append(RecordingStream(FIXTURE))
        return httpx2.Response(200, stream=streams[-1],
                               headers={"content-type": "text/event-stream"})

    llm, seen, _ = make_llm(respond)
    with llm.messages.stream(model="claude-haiku-5-5", max_tokens=64, messages=MSG) as s:
        next(iter(s.text_stream))
    assert streams[0].closed and len(seen) == 1


def test_bad_request_not_retried():
    body = {"error": {"type": "invalid_request_error", "message": "bad model"}}
    llm, seen, sleeps = make_llm(lambda r: httpx2.Response(400, json=body))
    with pytest.raises(FuelixError, match="400") as info:
        llm.messages.create(model="claude-haiku-5-5", max_tokens=5, messages=MSG)
    assert info.value.status == 400 and len(seen) == 1
    with pytest.raises(FuelixError, match="400") as info:
        stream_all(llm)
    assert info.value.status == 400 and "bad model" in str(info.value)
    assert len(seen) == 2 and sleeps == []


def embed_echo(request):
    """Each input's text as its vector, in reverse order of index."""
    payload = json.loads(request.content)
    inputs = payload["input"]
    items = [{"object": "embedding", "index": i, "embedding": [float(t)]}
             for i, t in enumerate(inputs)]
    return httpx2.Response(200, json={
        "object": "list", "model": "text-embedding-3-large", "data": items[::-1],
        "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)}})


def test_embed_batches_in_order_and_floats(monkeypatch, caplog):
    monkeypatch.setattr(llm_module, "EMBED_BATCH_INPUTS", 3)
    llm, seen, _ = make_llm(embed_echo)
    r = llm.embed("text-embedding-3-large", [str(i) for i in range(5)])
    assert r.vectors == [[0.0], [1.0], [2.0], [3.0], [4.0]]
    assert len(seen) == 2 and str(seen[0].url) == "https://fx.test/v1/embeddings"
    bodies = [json.loads(req.content) for req in seen]
    assert [len(b["input"]) for b in bodies] == [3, 2]
    assert all(b["encoding_format"] == "float" for b in bodies)
    assert all(b["model"] == "text-embedding-3-large" for b in bodies)
    assert r.usage == {"prompt_tokens": 5, "total_tokens": 5}
    lines = info_lines(caplog)
    assert len(lines) == 2 and "batch=1/2" in lines[0] and "attempts=1" in lines[0]


def test_embed_empty_sends_nothing():
    llm, seen, _ = make_llm(embed_echo)
    assert llm.embed("text-embedding-3-large", []).vectors == [] and seen == []


def test_embed_missing_vector_raises():
    body = {"object": "list", "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1},
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0]}]}
    llm, _, _ = make_llm(lambda r: httpx2.Response(200, json=body))
    with pytest.raises(FuelixError):
        llm.embed("m", ["a", "b"])


def call_create(llm):
    llm.messages.create(model="claude-haiku-5-5", max_tokens=5, messages=MSG)


def call_embed(llm):
    llm.embed("text-embedding-3-large", ["1"])


@pytest.mark.parametrize("failure", [httpx2.ReadTimeout, httpx2.ConnectError])
@pytest.mark.parametrize("call", [call_create, stream_all, call_embed])
def test_errors_are_fuelix_errors(failure, call):
    def respond(request):
        raise failure("boom", request=request)

    llm, seen, _ = make_llm(respond)
    with pytest.raises(FuelixError) as info:
        call(llm)
    assert KEY not in str(info.value)
    assert len(seen) == 4  # each path retries these 3 times


def test_invalid_stream_json_is_a_fuelix_error():
    llm, seen, _ = make_llm(lambda r: sse_response("event: message_start\ndata: {nope\n\n"))
    with pytest.raises(FuelixError, match="invalid"):
        stream_all(llm)
    assert len(seen) == 1


def _accumulate_type_error_on(call_number):
    """An `accumulate_event` stand-in that raises TypeError on its Nth call, as the SDK can."""
    from anthropic.lib.streaming import _messages

    real = _messages.accumulate_event
    calls = []

    def accumulate(**kwargs):
        calls.append(1)
        if len(calls) == call_number:
            raise TypeError("Unexpected event runtime type")
        return real(**kwargs)

    return accumulate


@pytest.mark.parametrize("case", ["only message_stop", "TypeError before text",
                                  "TypeError after text"])
def test_malformed_stream_is_a_fuelix_error(case, monkeypatch, caplog):
    from anthropic.lib.streaming import _messages

    body = FIXTURE
    if case == "only message_stop":
        body = sse({"type": "message_stop"}, "message_stop")
    elif case == "TypeError before text":
        monkeypatch.setattr(_messages, "accumulate_event", _accumulate_type_error_on(1))
    else:  # message_start, content_block_start, first delta, then the second delta fails
        monkeypatch.setattr(_messages, "accumulate_event", _accumulate_type_error_on(4))
    llm, seen, sleeps = make_llm(lambda r: sse_response(body))
    with pytest.raises(FuelixError, match="invalid reply"):
        stream_all(llm)
    assert len(seen) == 1 and sleeps == []
    assert any(r.name == LOGGER and r.levelno == logging.ERROR for r in caplog.records)


@pytest.mark.parametrize("call", [call_create, call_embed])
def test_unreadable_reply_is_a_fuelix_error(call, caplog):
    llm, seen, _ = make_llm(lambda r: httpx2.Response(
        200, content=b"<html>proxy</html>", headers={"content-type": "application/json"}))
    with pytest.raises(FuelixError, match="invalid reply"):
        call(llm)
    assert len(seen) == 1
    assert any(r.name == LOGGER and r.levelno == logging.ERROR for r in caplog.records)


def test_key_never_logged(caplog):
    """All paths at DEBUG, success and failure: neither logs nor errors carry the key."""
    def respond(request):
        if request.url.path == "/v1/embeddings":
            return embed_echo(request)
        if json.loads(request.content).get("stream"):
            return sse_response(FIXTURE)
        return httpx2.Response(401, json={"error": {"type": "authentication_error",
                                                    "message": "bad key"}})

    llm, _, _ = make_llm(respond)
    with pytest.raises(FuelixError) as info:
        call_create(llm)
    stream_all(llm)
    call_embed(llm)
    assert KEY not in str(info.value)
    assert caplog.records and all(KEY not in r.getMessage() for r in caplog.records)


def test_plan_batches():
    assert plan_batches([4, 4, 2, 6], max_tokens=10) == [range(0, 3), range(3, 4)]
    assert plan_batches([1] * 5, max_inputs=2) == [range(0, 2), range(2, 4), range(4, 5)]
    assert plan_batches([2, 8, 2], max_tokens=5) == [range(0, 1), range(1, 2), range(2, 3)]
    assert plan_batches([]) == []
    assert [len(b) for b in plan_batches([500] * 600)] == [256, 256, 88]
