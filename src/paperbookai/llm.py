"""FuelIX through the official SDKs: Anthropic-style messages, OpenAI-style embeddings.

The SDKs do the HTTP, SSE parsing and timeouts, and retry one-shot calls (MAX_RETRIES).
This module adds what PaperbookAI needs on top: Bearer auth against FuelIX, its own retry
loop for streams (only before the first text), embedding batches, one INFO line per call,
and FuelixError as the only error type callers see.
"""

import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NoReturn
import anthropic
import openai
from anthropic.lib.streaming import MessageStream
from paperbookai.config import FuelixConfig
from paperbookai.errors import PaperbookError
from paperbookai.tokens import count_tokens

logger = logging.getLogger("paperbookai.fuelix")

TIMEOUT = anthropic.Timeout(60.0, connect=10.0)

# Up to 3 retries after the first attempt. Streams wait these seconds before each retry,
# or what `retry-after` asks for, at most RETRY_AFTER_CAP.
MAX_RETRIES = 3
BACKOFF = (0.5, 1.0, 2.0)
RETRY_AFTER_CAP = 10.0

# Error types in a stream's `error` event that are worth retrying.
RETRYABLE_STREAM_ERRORS = frozenset({"overloaded_error", "api_error", "rate_limit_error"})

# One embeddings request holds at most this many tokens and inputs (Fuel iX refuses 300,000 tokens).
EMBED_BATCH_TOKENS = 128_000
EMBED_BATCH_INPUTS = 2048

# The SDKs read these from the environment when a client is built (custom headers, which can
# replace the Bearer key; base URLs; OpenAI organization and project; telemetry). None of them
# may affect a Fuel iX call, so they are hidden while the clients are built.
SDK_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_")

# What the SDK raises for a stream it cannot read: bad JSON (ValueError), events out of order
# (RuntimeError), or an event that is not a known type (TypeError).
UNREADABLE_STREAM = (ValueError, RuntimeError, TypeError)

MESSAGES = "/v1/messages"
EMBEDDINGS = "/v1/embeddings"
INVALID_REPLY = "FuelIX sent an invalid reply."


class FuelixError(PaperbookError):
    """A failed FuelIX call, after any retries. Never carries the API key.

    - `status`: the HTTP status of a refused reply, else None.
    - `error_type`: the error type FuelIX gave (body or stream `error` event), else "".
    """

    def __init__(self, message: str, *, status: int | None = None, error_type: str = ""):
        super().__init__(message)
        self.status = status
        self.error_type = error_type


@dataclass(frozen=True)
class EmbeddingResult:
    vectors: list[list[float]]
    model: str
    usage: dict


def plan_batches(
    counts: Sequence[int],
    max_tokens: int = EMBED_BATCH_TOKENS,
    max_inputs: int = EMBED_BATCH_INPUTS,
) -> list[range]:
    """Split token counts, in order, into consecutive index ranges that fit one request each.

    An input over `max_tokens` on its own gets a batch by itself.
    """
    batches: list[range] = []
    start = tokens = 0

    for i, n in enumerate(counts):
        if i > start and (tokens + n > max_tokens or i - start >= max_inputs):
            batches.append(range(start, i))
            start, tokens = i, 0
        tokens += n

    if len(counts) > start:
        batches.append(range(start, len(counts)))

    return batches


def text_of(message: Any) -> str:
    """The text blocks of a reply, joined. FuelIX replies can start with a thinking block."""
    return "".join(block.text for block in message.content if block.type == "text")


def retry_wait(attempt: int, headers: Any = None) -> float:
    """Seconds to wait before retry number `attempt` (1-based)."""
    wait = BACKOFF[attempt - 1]
    if headers is not None:
        try:
            wait = max(wait, float(headers.get("retry-after", "")))
        except ValueError:
            pass  # missing or an HTTP date: keep the planned wait

    return min(wait, RETRY_AFTER_CAP)


@contextmanager
def _sdk_env_hidden() -> Iterator[None]:
    """Hide every ANTHROPIC_* and OPENAI_* variable from `os.environ` inside the block.

    Arguments cannot override all of them (`ANTHROPIC_CUSTOM_HEADERS` adds headers whatever
    is passed), so they are taken out and put back on any exit, exceptions included. This
    briefly changes the process environment, which assumes the app's single-threaded use: no
    other thread reads it while the clients are built.
    """
    hidden = {
        name: os.environ.pop(name)
        for name in list(os.environ)
        if name.upper().startswith(SDK_ENV_PREFIXES)
    }
    try:
        yield
    finally:
        os.environ.update(hidden)


def _final_message(sdk_stream: MessageStream) -> Any | None:
    """The reply the SDK built from a stream read to its end, or None if it has none.

    The SDK builds it from `message_start`; a stream without one leaves nothing, which the SDK
    asserts against (or returns None for, under `python -O`).
    """
    try:
        return sdk_stream.get_final_message()
    except AssertionError:
        return None


def _is_retryable_status(status: int) -> bool:
    return status in (408, 429) or 500 <= status <= 599


def _error_details(exc: anthropic.APIError | openai.APIError) -> tuple[str, str]:
    """The (message, type) of a FuelIX error body; empty strings if it has none."""
    body: dict = exc.body if isinstance(exc.body, dict) else {}
    inner = body.get("error")
    error: dict = inner if isinstance(inner, dict) else body

    detail = error.get("message")
    error_type = error.get("type")

    return (detail if isinstance(detail, str) else ""), (
        error_type if isinstance(error_type, str) else ""
    )


def _fuelix_error(exc: anthropic.APIError | openai.APIError, attempts: int = 1) -> FuelixError:
    """The FuelixError for an SDK error. `attempts` > 1 is named in the message."""
    after = f" after {attempts} attempts" if attempts > 1 else ""

    if isinstance(exc, (anthropic.APITimeoutError, openai.APITimeoutError)):
        return FuelixError(f"Fuel iX did not respond (timed out{after}).")
    
    if isinstance(exc, (anthropic.APIConnectionError, openai.APIConnectionError)):
        return FuelixError(f"Fuel iX is unreachable{after}.")
    
    detail, error_type = _error_details(exc)

    status = getattr(exc, "status_code", None)

    if status is None or status == 200:  # an `error` event inside a stream
        reason = detail or error_type or "unknown error"
        return FuelixError(f"Fuel iX sent an error ({reason}){after}.", error_type=error_type)
    
    if _is_retryable_status(status):
        return FuelixError(
            f"Fuel iX is busy (HTTP {status}{after}); try again in a moment.",
            status=status,
            error_type=error_type,
        )
    
    message = f"Fuel iX refused the request (HTTP {status})"

    return FuelixError(
        message + (f": {detail}" if detail else "") + ".", status=status, error_type=error_type
    )


def _describe(exc: anthropic.APIError) -> str:
    """A short reason for a stream failure, for logs and the cut-off message."""
    match exc:
        case anthropic.APITimeoutError():
            return "timed out"
        case anthropic.APIConnectionError():
            return "connection lost"
        case anthropic.APIStatusError(status_code=status) if status != 200:
            return f"HTTP {status}"
    return _error_details(exc)[1] or "stream error"


def _stream_retryable(exc: anthropic.APIError) -> bool:
    """Whether a stream failure before its first text is worth retrying."""
    match exc:
        case anthropic.APITimeoutError():
            return True
        case anthropic.APIConnectionError():
            return True
        case anthropic.APIStatusError(status_code=status): 
            if status != 200:
                return _is_retryable_status(status)
            else:
                return _error_details(exc)[1] in RETRYABLE_STREAM_ERRORS
    return False

def _request_id(headers: Any) -> str:
    return headers.get("x-request-id") or headers.get("request-id") or "-"


def _log_call(
    path: str,
    model: str,
    started: float,
    usage: Any,
    attempts: int,
    request_id: str,
    *,
    first_text: float | None = None,
    extra: str = "",
) -> None:
    """The one INFO line of a call. `first_text` (seconds) is for streams."""
    logger.info(
        "Fuel iX %s model=%s latency=%.2fs%s input_tokens=%s output_tokens=%s attempts=%d "
        "request_id=%s%s",
        path,
        model or "-",
        time.monotonic() - started,
        "" if first_text is None else f" first_text={first_text:.2f}s",
        getattr(usage, "input_tokens", getattr(usage, "prompt_tokens", "-")),
        getattr(usage, "output_tokens", "-"),
        attempts,
        request_id,
        f" {extra}" if extra else "",
    )


def _log_failure(
    path: str, model: str, started: float, error: FuelixError, attempts: int | None = None
) -> None:
    """The ERROR line when a call gives up. `attempts` is None when the SDK did the retries."""
    logger.error(
        "Fuel iX %s failed: %s model=%s latency=%.2fs attempts=%s status=%s error_type=%s",
        path,
        error,
        model,
        time.monotonic() - started,
        "-" if attempts is None else attempts,
        error.status if error.status is not None else "-",
        error.error_type or "-",
    )


def _cut_off(reason: str, error_type: str = "") -> FuelixError:
    """The error for a stream that fails after its first text, which is never retried."""
    return FuelixError(f"The answer was cut off ({reason}).", error_type=error_type)


def _event_text(event: Any) -> str:
    """The text of a stream event that carries reply text, else ""."""
    if event.type == "content_block_delta" and event.delta.type == "text_delta":
        return event.delta.text
    return ""


class ReplyStream:
    """What `messages.stream()` yields: an open SDK stream whose first text is already read.

    `text_stream` gives that first piece, then the rest. A failure from here on is never
    retried, since the caller may have shown text: it raises FuelixError. So does a stream
    that ends before `message_stop`.
    """

    def __init__(
        self,
        sdk_stream: MessageStream,
        first: str | None,
        stopped: bool,
        on_done: Callable[[Any], None],
        on_error: Callable[[FuelixError], None],
    ) -> None:
        self._sdk_stream = sdk_stream
        self._first = first
        self._stopped = stopped
        self._on_done = on_done
        self._on_error = on_error
        self._final: Any | None = None
        self._error: FuelixError | None = None

    @cached_property
    def text_stream(self) -> Iterator[str]:
        return self._texts()

    def _texts(self) -> Iterator[str]:
        shown = self._first is not None
        if self._first is not None:
            yield self._first
        try:
            for event in self._sdk_stream:
                if event.type == "message_stop":
                    self._stopped = True
                elif text := _event_text(event):
                    shown = True
                    yield text
        except anthropic.APIError as exc:
            self._fail(_cut_off(_describe(exc), _error_details(exc)[1]))
        except UNREADABLE_STREAM:
            self._fail(_cut_off("invalid reply"))
        if not self._stopped:
            self._fail(_cut_off("ended before message_stop"))
        final = _final_message(self._sdk_stream)
        if final is None:  # e.g. a stream whose only event is `message_stop`
            self._fail(_cut_off("invalid reply") if shown else FuelixError(INVALID_REPLY))
        self._final = final
        self._on_done(final)

    def _fail(self, error: FuelixError) -> NoReturn:
        self._error = error
        self._on_error(error)
        raise error from None

    def get_final_message(self) -> Any:
        """The whole reply (`stop_reason`, `model`, `usage`), once the stream is read to the end.

        Raises the stream's FuelixError if it failed.
        """
        for _ in self.text_stream:
            pass
        if self._final is None:
            raise self._error or FuelixError(INVALID_REPLY)
        return self._final

    def close(self) -> None:
        self._sdk_stream.close()


class _Messages:
    """`create` and `stream` as in the Anthropic SDK, plus logging, retries and FuelixError."""

    def __init__(
        self,
        sdk: anthropic.Anthropic,
        streaming_sdk: anthropic.Anthropic,
        sleep: Callable[[float], None],
    ) -> None:
        self._sdk = sdk
        self._streaming_sdk = streaming_sdk  # max_retries=0: the stream loop below retries
        self._sleep = sleep

    def create(self, **kwargs: Any) -> Any:
        started = time.monotonic()
        logger.debug("Fuel iX %s request: %s", MESSAGES, kwargs)
        try:
            raw = self._sdk.messages.with_raw_response.create(**kwargs)
            reply = raw.parse()
        except anthropic.APIError as exc:
            error = _fuelix_error(exc)
            _log_failure(MESSAGES, kwargs.get("model", "-"), started, error)
            raise error from None
        except ValueError:  # a 200 whose body is not a readable reply
            error = FuelixError(INVALID_REPLY)
            _log_failure(MESSAGES, kwargs.get("model", "-"), started, error)
            raise error from None
        _log_call(
            MESSAGES,
            reply.model,
            started,
            reply.usage,
            raw.retries_taken + 1,
            _request_id(raw.headers),
        )
        logger.debug("Fuel iX %s reply: %s", MESSAGES, text_of(reply))
        return reply

    @contextmanager
    def stream(self, **kwargs: Any) -> Iterator[ReplyStream]:
        """Stream a reply. Leaving the block, on any path, closes the response."""
        reply = self._open_stream(kwargs)
        try:
            yield reply
        finally:
            reply.close()

    def _open_stream(self, kwargs: dict[str, Any]) -> ReplyStream:
        """Send the request and read up to the first text, retrying failures until then."""
        model = kwargs.get("model", "-")
        started = time.monotonic()
        logger.debug("Fuel iX %s request: %s", MESSAGES, kwargs)
        attempt = 0
        while True:
            attempt += 1
            sdk_stream: MessageStream | None = None
            headers = None
            try:
                sdk_stream = self._streaming_sdk.messages.stream(**kwargs).__enter__()
                first, stopped = self._read_to_first_text(sdk_stream)
            except anthropic.APIError as exc:
                if sdk_stream is not None:
                    sdk_stream.close()
                reason = _describe(exc)
                if not _stream_retryable(exc) or attempt > MAX_RETRIES:
                    error = _fuelix_error(exc, attempt)
                    _log_failure(MESSAGES, model, started, error, attempt)
                    raise error from None
                if isinstance(exc, anthropic.APIStatusError):
                    headers = exc.response.headers
            except UNREADABLE_STREAM:
                if sdk_stream is not None:
                    sdk_stream.close()
                error = FuelixError(INVALID_REPLY)
                _log_failure(MESSAGES, model, started, error, attempt)
                raise error from None
            except BaseException:  # Ctrl+C while waiting for the first text
                if sdk_stream is not None:
                    sdk_stream.close()
                raise
            else:
                if first is not None or stopped:
                    return self._reply_stream(sdk_stream, first, stopped, model, started, attempt)
                sdk_stream.close()
                reason = "ended before message_stop"
                if attempt > MAX_RETRIES:
                    error = FuelixError(
                        f"Fuel iX ended the reply early (after {attempt} attempts)."
                    )
                    _log_failure(MESSAGES, model, started, error, attempt)
                    raise error
            wait = retry_wait(attempt, headers)
            logger.warning(
                "Fuel iX %s attempt %d failed (%s), retrying in %.1fs",
                MESSAGES,
                attempt,
                reason,
                wait,
            )
            self._sleep(wait)

    @staticmethod
    def _read_to_first_text(sdk_stream: MessageStream) -> tuple[str | None, bool]:
        """(first text piece or None, whether `message_stop` came). Reads no further."""
        for event in sdk_stream:            
            if event.type == "message_stop":
                return None, True
            if text := _event_text(event):
                return text, False
        return None, False

    def _reply_stream(
        self,
        sdk_stream: MessageStream,
        first: str | None,
        stopped: bool,
        model: str,
        started: float,
        attempts: int,
    ) -> ReplyStream:
        first_text = None if first is None else time.monotonic() - started

        def on_done(final: Any) -> None:
            _log_call(
                MESSAGES,
                final.model,
                started,
                final.usage,
                attempts,
                _request_id(sdk_stream.response.headers),
                first_text=first_text,
            )
            logger.debug("Fuel iX %s reply: %s", MESSAGES, text_of(final))

        def on_error(error: FuelixError) -> None:
            _log_failure(MESSAGES, model, started, error, attempts)

        return ReplyStream(sdk_stream, first, stopped, on_done, on_error)


class FuelixLLM:
    """Chat (`.messages.create` / `.messages.stream`) and `.embed` against FuelIX."""

    def __init__(
        self,
        config: FuelixConfig,
        *,
        anthropic_http: Any = None,
        openai_http: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # An explicit auth_token makes the SDK send Bearer and skip its credential lookup.
        # Every client, the with_options copy included (it reruns __init__), is built with the
        # SDK env vars hidden: only FuelixConfig decides the key, host and headers.
        with _sdk_env_hidden():
            self._anthropic = anthropic.Anthropic(
                base_url=config.base_url,
                auth_token=config.api_key,
                max_retries=MAX_RETRIES,
                timeout=TIMEOUT,
                http_client=anthropic_http,
            )
            self._openai = openai.OpenAI(
                base_url=f"{config.base_url}/v1",
                api_key=config.api_key,
                max_retries=MAX_RETRIES,
                timeout=TIMEOUT,
                http_client=openai_http,
            )
            # Shares the HTTP client; its retries would multiply with the stream loop's.
            streaming = self._anthropic.with_options(max_retries=0)
        self.messages = _Messages(self._anthropic, streaming, sleep)

    def embed(self, model: str, inputs: list[str]) -> EmbeddingResult:
        """One vector per input, in input order, sent in batches (see EMBED_BATCH_TOKENS)."""
        counts = [count_tokens(text) for text in inputs]
        batches = plan_batches(counts, EMBED_BATCH_TOKENS, EMBED_BATCH_INPUTS)
        vectors: list[list[float]] = []
        usage: dict[str, int] = {}
        reported = model

        for number, batch in enumerate(batches, start=1):
            started = time.monotonic()

            try:
                raw = self._openai.embeddings.with_raw_response.create(
                    model=model,
                    input=list(inputs[batch.start : batch.stop]),
                    encoding_format="float",  # the SDK asks for base64 unless told otherwise
                )
                reply = raw.parse()

            except openai.APIError as exc:
                error = _fuelix_error(exc)
                _log_failure(EMBEDDINGS, model, started, error)
                raise error from None
            
            except ValueError:  # a 200 whose body is not a readable reply
                error = FuelixError(INVALID_REPLY)
                _log_failure(EMBEDDINGS, model, started, error)
                raise error from None
            
            data = sorted(reply.data, key=lambda item: item.index)

            if [item.index for item in data] != list(range(len(batch))):
                error = FuelixError(
                    "Fuel iX /v1/embeddings did not return one vector for each input."
                )
                _log_failure(EMBEDDINGS, model, started, error)
                raise error
            
            vectors.extend(item.embedding for item in data)

            _log_call(
                EMBEDDINGS,
                reply.model,
                started,
                reply.usage,
                raw.retries_taken + 1,
                _request_id(raw.headers),
                extra=f"batch={number}/{len(batches)} inputs={len(batch)} "
                f"tokens={sum(counts[batch.start : batch.stop])}",
            )

            reported = reply.model or reported

            for key in ("prompt_tokens", "total_tokens"):
                usage[key] = usage.get(key, 0) + (getattr(reply.usage, key, 0) or 0)

        return EmbeddingResult(vectors=vectors, model=reported, usage=usage)

    def close(self) -> None:
        self._anthropic.close()
        self._openai.close()
