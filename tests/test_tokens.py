import hashlib
import importlib.resources
import tempfile

import pytest

from paperbookai.errors import TokenizerError
from paperbookai.tokens import (
    CL100K_SHA256,
    count_tokens,
    decode,
    encode,
    encoding,
    load_encoding,
)


def test_counts_match_fuelix():  # Fuel iX reports 5 prompt tokens for this
    assert count_tokens("attention is all you need") == 5


def test_round_trip():
    enc = encoding()
    text = "Transformers use self-attention. ∑ α_i · v_i — 注意力"
    assert enc.decode(enc.encode(text)) == text


def test_special_token_text_counts_as_plain_text():
    assert count_tokens("see <|endoftext|> here") > 3


def test_loads_without_network_or_cache(tmp_path, monkeypatch):
    # empty temp folder, no tiktoken cache env; no_network fixture blocks sockets
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    monkeypatch.delenv("DATA_GYM_CACHE_DIR", raising=False)
    encoding.cache_clear()
    assert count_tokens("hello world") == 2
    assert list(tmp_path.iterdir()) == []  # nothing written to a cache


def test_damaged_file_raises_tokenizer_error():
    with pytest.raises(TokenizerError, match="sha256"):
        load_encoding(b"not the real file")


def test_bundled_file_is_package_data():
    data = (importlib.resources.files("paperbookai") / "data" / "cl100k_base.tiktoken").read_bytes()
    assert hashlib.sha256(data).hexdigest() == CL100K_SHA256


def test_encode_decode_round_trip():
    assert decode(encode("Attention is all you need.")) == "Attention is all you need."


def test_encode_treats_special_tokens_as_text():
    ids = encode("<|endoftext|>")
    assert len(ids) == count_tokens("<|endoftext|>") > 1
