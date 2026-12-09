"""RAG evaluation: does retrieval put the right page in the top 5?

Opt-in and paid (embeddings only): `PAPERBOOKAI_LIVE=1 uv run pytest tests/test_rag_eval.py -s`.
Both test PDFs go into one collection, as they would in one notebook. Until a baseline
run sets thresholds, this prints its numbers and asserts nothing about them.

Chunking strategies are tried one by one from PAPERBOOKAI_RAG_CHUNKERS, a comma list
(default: the app's own size). `350` is the app's token windows at that size; `sec350`
splits at headings first and cuts long sections to 350 tokens (see rag_chunkers.py);
`sec350h` also puts the section heading on every window. Overlap is the app's value.
"""

import os

import pytest
from rag_cases import DATA, HARD_CASES_PATH, RagCase, load_rag_cases
from rag_chunkers import section_chunks
from rag_excerpts import EXCERPTS_PATH, load_excerpts, save_excerpts

from paperbookai.config import load_app_config
from paperbookai.ingest import (
    CHUNK_OVERLAP,
    CHUNK_TOKENS,
    chunk_pages,
    embed_chunks,
    extract_pages,
    keep_pages,
)
from paperbookai.llm import FuelixLLM
from paperbookai.models import EMBEDDING_MODEL, NOT_FOUND_CUTOFF, TOP_K, Notebook
from paperbookai.retrieval import SemanticRetriever
from paperbookai.storage.vectors import Chunk, ChunkHit, VectorStore

pytestmark = pytest.mark.live

CASES = load_rag_cases()
STRATEGIES = os.environ.get("PAPERBOOKAI_RAG_CHUNKERS", str(CHUNK_TOKENS)).split(",")
RESULTS: dict[str, dict] = {}


def _chunker(strategy: str):
    """`350` -> app windows; `sec350` -> sections then windows; `sec350h` -> with headings."""
    if strategy.startswith("sec"):
        with_heading = strategy.endswith("h")
        size = int(strategy[3:].rstrip("h"))
        return lambda pages: section_chunks(pages, size, CHUNK_OVERLAP, heading_prefix=with_heading)
    size = int(strategy)

    def windows(pages):
        patch = pytest.MonkeyPatch()
        patch.setattr("paperbookai.ingest.CHUNK_TOKENS", size)
        try:
            return chunk_pages(pages)
        finally:
            patch.undo()

    return windows


@pytest.fixture(scope="module")
def client():
    client = FuelixLLM(load_app_config().fuelix)
    yield client
    client.close()


@pytest.fixture(scope="module", params=STRATEGIES, ids=STRATEGIES)
def retriever_and_notebook(request, client, tmp_path_factory):
    size = request.param
    chunker = _chunker(size)
    store = VectorStore(tmp_path_factory.mktemp(f"rag_eval_chroma_{size}"))
    notebook = Notebook(
        id="rag-eval", name="rag-eval", embedding_model=EMBEDDING_MODEL,
        collection="rag_eval", created_at="",
    )
    chunk_count = 0
    for pdf in sorted({c.pdf for c in CASES if c.pdf}):
        kept, _ = keep_pages(extract_pages((DATA / "pdfs" / pdf).read_bytes(), pdf), pdf)
        chunks = chunker(kept)
        vectors = embed_chunks(client, EMBEDDING_MODEL, chunks)
        store.add(notebook.collection, [
            Chunk(id=f"{pdf}:{i}", text=c.text, embedding=v, source_id=pdf, filename=pdf,
                  page_start=c.page_start, page_end=c.page_end)
            for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
        ])
        chunk_count += len(chunks)
    yield SemanticRetriever(client, store), notebook, size, chunk_count


def _rank_of_hit(case: RagCase, hits: list[ChunkHit]) -> int | None:
    """1-based rank of the first chunk from the expected PDF covering an expected page."""
    for rank, hit in enumerate(hits, start=1):
        if hit.filename == case.pdf and any(hit.page_start <= p <= hit.page_end for p in case.pages):
            return rank
    return None


def test_rag_report(retriever_and_notebook):
    retriever, notebook, size, chunk_count = retriever_and_notebook
    answerable, out_of_scope = [], []

    print(f"\n=== chunking {size} ({chunk_count} chunks) ===")
    print(f"{'id':26} {'rank':>4} {'best':>6}  top-5 (file:pages)")
    for case in CASES:
        hits = retriever.retrieve(notebook, case.question, TOP_K)
        best = hits[0].similarity
        where = " ".join(f"{h.filename[:4]}:{h.page_start}-{h.page_end}" for h in hits)
        if case.kind == "answerable":
            rank = _rank_of_hit(case, hits)
            answerable.append((case, rank, best))
            print(f"{case.id:26} {rank or '-':>4} {best:6.3f}  {where}")
        else:
            out_of_scope.append((case, best))
            print(f"{case.id:26} {'n/a':>4} {best:6.3f}  {where}")

    hit_count = sum(1 for _, rank, _ in answerable if rank)
    top1 = sum(1 for _, rank, _ in answerable if rank == 1)
    print(f"\nHit rate @{TOP_K}: {hit_count}/{len(answerable)}  (rank 1: {top1})")
    print("Misses:", [c.id for c, rank, _ in answerable if not rank] or "none")
    weakest = min(best for _, _, best in answerable)
    strongest_out = max(best for _, best in out_of_scope)
    print(f"Lowest best-similarity, answerable:   {weakest:.3f}")
    print(f"Highest best-similarity, out of scope: {strongest_out:.3f}")
    print(f"Current not-found cutoff: {NOT_FOUND_CUTOFF}")
    RESULTS[size] = {
        "chunks": chunk_count, "hits": hit_count, "total": len(answerable), "top1": top1,
        "mrr": sum(1 / r for _, r, _ in answerable if r) / len(answerable),
        "misses": [c.id for c, r, _ in answerable if not r],
        "weakest": weakest, "strongest_out": strongest_out,
    }


def test_rag_size_comparison():
    if len(RESULTS) < 2:
        pytest.skip("needs two or more chunk sizes")
    print(f"\n{'chunking':>9} {'chunks':>6} {'hit@5':>7} {'rank1':>6} {'MRR':>6} "
          f"{'weakest ans':>11} {'top out':>8} {'gap':>6}  misses")
    for size, r in RESULTS.items():
        print(f"{size:>9} {r['chunks']:>6} {r['hits']:>3}/{r['total']:<3} {r['top1']:>6} "
              f"{r['mrr']:6.3f} {r['weakest']:11.3f} {r['strongest_out']:8.3f} "
              f"{r['weakest'] - r['strongest_out']:6.3f}  {r['misses'] or '-'}")


def test_save_excerpts(retriever_and_notebook):
    """Saves the top-5 chunks of every RAG and hard question for the prompt evaluation.

    Only with PAPERBOOKAI_SAVE_EXCERPTS=1 (adds the questions not saved yet) or `refresh`
    (redoes every question), and only at the app's own chunk size, so a comparison run
    never overwrites the saved file.
    """
    retriever, notebook, size, _ = retriever_and_notebook
    if os.environ.get("PAPERBOOKAI_SAVE_EXCERPTS") not in ("1", "refresh") or size != str(CHUNK_TOKENS):
        pytest.skip("set PAPERBOOKAI_SAVE_EXCERPTS=1 and use the app's chunk size")
    cases = CASES + load_rag_cases(HARD_CASES_PATH)
    refresh = os.environ["PAPERBOOKAI_SAVE_EXCERPTS"] == "refresh"
    saved = load_excerpts(EXCERPTS_PATH) if EXCERPTS_PATH.exists() and not refresh else {}
    saved.update({c.id: retriever.retrieve(notebook, c.question, TOP_K)
                  for c in cases if c.id not in saved})
    save_excerpts(EXCERPTS_PATH, saved)
    print(f"\n{len(saved)} questions have saved excerpts in {EXCERPTS_PATH}")
