"""Chunks + vectors -> persistent index, and back.

This is the only module in the project that imports chromadb. Everything else
speaks in plain dicts - the same shape chunker.py already produces, plus a
`score` on the way out. Replacing Chroma later means rewriting this file and
nothing else.

Client and collection are cached per process. Opening the store costs a SQLite
connection plus loading the HNSW index; chat.py asks 20 questions in one process
and should pay that once.
"""

import random

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from src.rag.config import CHROMA_DIR, COLLECTION_NAME, NEIGHBOUR_WINDOW, TOP_K

# Chroma refuses a single call larger than its own limit (get_max_batch_size(),
# ~5461 locally). 94 chunks fit in one call today; 40 PDFs would not.
_BATCH = 500

_client: chromadb.ClientAPI | None = None
_collection: chromadb.Collection | None = None


def _get_client() -> chromadb.ClientAPI:
    """Return the process-wide client, opening ./chroma_db on first use."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(
            path=str(CHROMA_DIR),
            settings=Settings(anonymized_telemetry=False),  # nothing leaves this machine
        )
    return _client


def get_collection() -> chromadb.Collection:
    """Return the process-wide collection, creating it on first use."""
    global _collection
    if _collection is None:
        _collection = _get_client().get_or_create_collection(
            name=COLLECTION_NAME,
            # Vectors arrive normalized from embedder.py, so cosine distance is
            # exactly 1 - similarity, which is the score query() reports.
            configuration={"hnsw": {"space": "cosine"}},
        )
    return _collection


def upsert_chunks(chunks: list[dict], vectors: list[list[float]]) -> None:
    """Write chunks and their vectors to the index, replacing any same ID.

    upsert, not add: re-running ingest.py on the same folder must leave the
    chunk count unchanged, and chunker.py already builds a stable ID.
    """
    collection = get_collection()
    for start in range(0, len(chunks), _BATCH):
        batch = chunks[start:start + _BATCH]
        collection.upsert(
            ids=[chunk["id"] for chunk in batch],
            embeddings=vectors[start:start + _BATCH],
            documents=[chunk["text"] for chunk in batch],
            # Chroma metadata takes only str/int/float/bool. The text lives in
            # `documents`, which a query returns anyway - no reason to store it twice.
            metadatas=[
                {
                    "file": chunk["file"],
                    "page": chunk["page"],
                    "chunk_index": chunk["chunk_index"],
                    "seq": chunk["seq"],
                }
                for chunk in batch
            ],
        )


def count() -> int:
    """How many chunks are indexed. 0 means: tell the user to run ingest.py."""
    return get_collection().count()


def _to_chunk(chunk_id: str, text: str, metadata: dict, distance: float | None = None) -> dict:
    """Chroma's parallel arrays -> the dict shape the rest of the project speaks.

    Chroma reports a DISTANCE (smaller is better); everything else here talks
    similarity (bigger is better). With normalized vectors in a cosine space the
    conversion is exact, not approximate: distance = 1 - similarity.
    """
    chunk = {"id": chunk_id, "text": text, **metadata}
    if distance is not None:
        chunk["score"] = 1.0 - distance
    return chunk

# embedding from user query
def query(vector: list[float], top_k: int = TOP_K) -> list[dict]:
    """The top_k chunks closest to `vector`, best first.

    No threshold: even a weak best hit is returned. Deciding "this is not in the
    documentation" belongs to the grounding prompt, not to the database - the
    measured scale puts a valid paraphrase at 0.51, which any sane-looking
    cutoff would throw away.
    """
    result = get_collection().query(
        query_embeddings=[vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    # Chroma answers a LIST of questions, so every field is a list of lists.
    # We always ask one, hence the [0] - and it stops here, at the boundary.
    return [
        _to_chunk(chunk_id, text, metadata, distance)
        for chunk_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def get_neighbours(file: str, seq: int, window: int = NEIGHBOUR_WINDOW) -> list[dict]:
    """Chunks of `file` whose seq is within `window` of `seq`, in reading order.

    Filtering by file is not decoration: seq is unique inside one document, not
    across the corpus, so without it seq=12 of one PDF drags in seq=11 of another.
    """
    result = get_collection().get(
        where={
            "$and": [
                {"file": {"$eq": file}},
                {"seq": {"$gte": seq - window}},
                {"seq": {"$lte": seq + window}},
            ]
        },
        include=["documents", "metadatas"],
    )
    chunks = [
        _to_chunk(chunk_id, text, metadata)
        for chunk_id, text, metadata in zip(
            result["ids"], result["documents"], result["metadatas"]
        )
    ]
    return sorted(chunks, key=lambda chunk: chunk["seq"])


def sample(n: int) -> list[dict]:
    """n random chunks, for `ingest.py --inspect N`.

    get(limit=n) would return the FIRST n by insertion order - always the same
    opening page. Pulling the ids alone is cheap (94 strings) and lets us pick.
    """
    ids = get_collection().get(include=[])["ids"]
    picked = random.sample(ids, min(n, len(ids)))
    result = get_collection().get(ids=picked, include=["documents", "metadatas"])
    return [
        _to_chunk(chunk_id, text, metadata)
        for chunk_id, text, metadata in zip(
            result["ids"], result["documents"], result["metadatas"]
        )
    ]


def reset() -> None:
    """Drop the collection so the next ingest starts from an empty index."""
    global _collection
    try:
        _get_client().delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass                 # already absent - that is the desired state
    _collection = None       # the cache would point at something deleted


def files_and_pages() -> dict[str, set[int]]:
    """{filename: {page numbers}} for everything indexed.

    Exists so eval.py can validate its golden set without importing chromadb:
    one typo in expected_file reports a 0% hit rate from a system that works.
    """
    result = get_collection().get(include=["metadatas"])
    inventory: dict[str, set[int]] = {}
    for metadata in result["metadatas"]:
        inventory.setdefault(metadata["file"], set()).add(metadata["page"])
    return inventory


def file_stats() -> list[dict]:
    """[{file, pages, chunks}] per indexed document, for the UI sidebar.

    One pass over the metadata, not one query per file: the sidebar renders on
    every page load, and 4 documents today can be 40 tomorrow.
    """
    result = get_collection().get(include=["metadatas"])
    pages: dict[str, set[int]] = {}
    counts: dict[str, int] = {}
    for metadata in result["metadatas"]:
        file = metadata["file"]
        pages.setdefault(file, set()).add(metadata["page"])
        counts[file] = counts.get(file, 0) + 1
    return [{"file": file, "pages": len(pages[file]), "chunks": counts[file]}
            for file in sorted(pages)]
