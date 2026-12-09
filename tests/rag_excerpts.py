"""Saved retrieval results for the prompt evaluation.

Each RAG question is stored with the top chunks the app retrieves for it, so every
candidate prompt is tried on the same excerpts and no embeddings are needed per run.
`data/prompt_eval/excerpts.json` holds the RAG and hard questions; `test_save_excerpts` in
`test_rag_eval.py` writes it and `load_excerpts` reads it.
"""

import json
from dataclasses import asdict
from pathlib import Path

from paperbookai.storage.vectors import ChunkHit

EXCERPTS_PATH = Path(__file__).parent / "data" / "prompt_eval" / "excerpts.json"


def save_excerpts(path: Path, hits_by_case: dict[str, list[ChunkHit]]) -> None:
    data = {case_id: [asdict(h) for h in hits] for case_id, hits in hits_by_case.items()}
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load_excerpts(path: Path = EXCERPTS_PATH) -> dict[str, list[ChunkHit]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {case_id: [ChunkHit(**h) for h in hits] for case_id, hits in data.items()}
