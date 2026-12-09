from rag_excerpts import load_excerpts, save_excerpts

from paperbookai.storage.vectors import ChunkHit


def test_excerpts_round_trip(tmp_path):
    hits = {
        "q1": [ChunkHit("a:0", "texto com acentuação", "a", "a.pdf", 2, 3, 0.61)],
        "q2": [],
    }
    path = tmp_path / "excerpts.json"
    save_excerpts(path, hits)
    assert load_excerpts(path) == hits
