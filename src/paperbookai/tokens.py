"""Token counting with the bundled cl100k_base tokenizer (no downloads, no cache)."""

import base64
import functools
import hashlib
import importlib.resources
from collections.abc import Sequence
import tiktoken
from paperbookai.errors import TokenizerError

CL100K_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"

# Copied from tiktoken_ext.openai_public.cl100k_base.
PAT_STR = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""
SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|endofprompt|>": 100276,
}


def load_encoding(data: bytes) -> tiktoken.Encoding:
    """Build the encoding from the raw ranks file, checking its sha256 first."""
    if hashlib.sha256(data).hexdigest() != CL100K_SHA256:
        raise TokenizerError(
            "The bundled tokenizer file does not match its expected sha256; "
            "reinstall paperbookai."
        )
    
    ranks: dict[bytes, int] = {}

    for line in data.splitlines():
        if not line:
            continue
        token, rank = line.split()
        ranks[base64.b64decode(token)] = int(rank)
        
    return tiktoken.Encoding(
        name="cl100k_base",
        pat_str=PAT_STR,
        mergeable_ranks=ranks,
        special_tokens=SPECIAL_TOKENS,
    )


@functools.cache
def encoding() -> tiktoken.Encoding:
    """The cl100k_base encoding, loaded once from the package data."""
    try:
        data = (
            importlib.resources.files("paperbookai") / "data" / "cl100k_base.tiktoken"
        ).read_bytes()
    except OSError as exc:
        raise TokenizerError(
            "The bundled tokenizer file is missing; reinstall paperbookai."
        ) from exc
    return load_encoding(data)


def count_tokens(text: str) -> int:
    """Count tokens, treating special-token strings as plain text."""
    return len(encoding().encode(text, disallowed_special=()))


def encode(text: str) -> list[int]:
    """Encode text to token ids, treating special-token strings as plain text."""
    return encoding().encode(text, disallowed_special=())


def decode(tokens: Sequence[int]) -> str:
    """Decode token ids back to text."""
    return encoding().decode(list(tokens))
