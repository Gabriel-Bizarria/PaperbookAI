"""Test doubles shared across tests."""

import hashlib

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
