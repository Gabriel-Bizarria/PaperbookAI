import logging
from pathlib import Path

import pytest

from paperbookai.errors import IngestError
from paperbookai.llm import EmbeddingResult, FuelixError
from paperbookai.ingest import TextChunk, embed_chunks, prepare
from paperbookai.models import IngestStage
from fakes import FakeEmbedder

MODEL = "text-embedding-3-large"
ATTENTION = (
    Path(__file__).parent / "data" / "pdfs" / "attention_is_all_you_need_article.pdf"
)
CHUNKS = [TextChunk(f"text {i}", 1, 1) for i in range(3)]


class StubEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors

    def embed(self, model, inputs):
        return EmbeddingResult(vectors=self.vectors, model=model, usage={})


def test_embed_chunks_returns_vectors_in_order():
    fake = FakeEmbedder()
    vectors = embed_chunks(fake, MODEL, CHUNKS)
    assert vectors == [fake.vector_for(c.text) for c in CHUNKS]
    assert fake.calls == [(MODEL, [c.text for c in CHUNKS])]


def test_embed_chunks_wrong_count_raises():
    with pytest.raises(IngestError):
        embed_chunks(StubEmbedder([[1.0] * 8, [1.0] * 8]), MODEL, CHUNKS)


@pytest.mark.parametrize(
    "vectors",
    [
        [[1.0] * 8, [1.0] * 7, [1.0] * 8],
        [[], [], []],
    ],
)
def test_embed_chunks_mixed_dimensions_raise(vectors):
    with pytest.raises(IngestError):
        embed_chunks(StubEmbedder(vectors), MODEL, CHUNKS)


def test_embed_chunks_model_mismatch_warns(caplog):
    fake = FakeEmbedder(reported_model="other-model")
    with caplog.at_level(logging.WARNING, logger="paperbookai.ingest"):
        vectors = embed_chunks(fake, MODEL, CHUNKS)
    assert len(vectors) == 3
    warnings_ = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings_) == 1
    assert MODEL in warnings_[0].getMessage()
    assert "other-model" in warnings_[0].getMessage()


def test_embed_chunks_empty_skips_call():
    fake = FakeEmbedder()
    assert embed_chunks(fake, MODEL, []) == []
    assert fake.calls == []


def test_prepare_reports_stages_in_order():
    stages: list[IngestStage] = []
    prepared = prepare(ATTENTION.read_bytes(), ATTENTION.name, FakeEmbedder(), MODEL, stages.append)
    assert stages == [IngestStage.EXTRACTING, IngestStage.EMBEDDING]
    assert prepared.page_count == 11
    assert len(prepared.vectors) == len(prepared.chunks) > 0


def test_prepare_fuelix_error_propagates():
    with pytest.raises(FuelixError):
        prepare(ATTENTION.read_bytes(), ATTENTION.name, FakeEmbedder(fail_on_call=1), MODEL)
