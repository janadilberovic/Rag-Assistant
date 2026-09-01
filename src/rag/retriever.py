"""Question -> ranked chunks, and ranked chunks -> readable context.

Policy lives here. store.py knows HOW to ask Chroma for neighbours; this file
decides WHETHER to ask, how far, and in what order the answer is assembled.
Nothing above it - search.py, chat.py, eval.py - needs to know that
NEIGHBOUR_EXPANSION exists.

retrieve() and expand() are separate on purpose. eval.py measures "is the right
document in the top-k" against retrieve(); if neighbours were mixed into that
same list, the hit rate would climb without retrieval improving at all.
"""

from src.rag import store
from src.rag.config import NEIGHBOUR_EXPANSION, NEIGHBOUR_WINDOW, TOP_K
from src.rag.embedder import embed_query


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Rank the index against one question, best first.

    The question is not normalized. Measured on bge-m3, "Šta je ER dijagram?"
    and "Sta je ER dijagram?" score 0.990 against each other, so the vector path
    is already diacritic-insensitive; stripping č/ć/š/ž/đ would only be needed
    on a keyword path, where the comparison is letter by letter.
    """
    return store.query(embed_query(question), top_k)


def expand(hits: list[dict]) -> list[dict]:
    """Hits plus their neighbours, deduped, in an order an LLM can read.

    Only generator.py calls this. Neighbours carry no score - they were never
    ranked against the question - so they must never reach a metric that counts
    hits.
    """
    context = {hit["id"]: hit for hit in hits}
    if NEIGHBOUR_EXPANSION:
        for hit in hits:
            for neighbour in store.get_neighbours(hit["file"], hit["seq"], NEIGHBOUR_WINDOW):
                # setdefault, not plain assignment: a neighbour that is itself a
                # hit must keep its score. Measured: 15 chunks collapse to 13.
                context.setdefault(neighbour["id"], neighbour)
    return _in_reading_order(list(context.values()))


def _in_reading_order(chunks: list[dict]) -> list[dict]:
    """Group by file, ascending seq inside a file, best-scoring file first.

    Sorting purely by score tears a hit away from the neighbour that completes
    its sentence - which was the whole reason to fetch neighbours. Sorting
    purely by (file, seq) buries the most relevant document at the bottom of
    the prompt. This does both.
    """
    best: dict[str, float] = {}
    for chunk in chunks:
        score = chunk.get("score", 0.0)          # neighbours have no score
        if score > best.get(chunk["file"], 0.0):
            best[chunk["file"]] = score
    # Minus in front of the score sorts it descending while seq stays ascending.
    return sorted(chunks, key=lambda chunk: (-best[chunk["file"]], chunk["file"], chunk["seq"]))
