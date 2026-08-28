"""Text -> vectors.

The model is loaded once per process and cached. Loading bge-m3 costs ~10-30 s
and roughly 2 GB of RAM; encoding one question costs ~0.2 s. Loading it per call
would eat the whole 15 s answer budget before Gemini is even reached.

Documents and queries go through separate functions on purpose: the e5 family
needs "passage: " / "query: " prefixes and silently loses accuracy without them,
while bge-m3 needs none. Keeping the two apart means switching EMBED_MODEL
touches this file and nothing else.
"""

from sentence_transformers import SentenceTransformer

from src.rag.config import EMBED_MODEL

_model: SentenceTransformer | None = None

_IS_E5 = "e5" in EMBED_MODEL.lower()
_DOC_PREFIX = "passage: " if _IS_E5 else ""
_QUERY_PREFIX = "query: " if _IS_E5 else ""


def get_model() -> SentenceTransformer:
    """Return the process-wide model, loading it on first use."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _encode(texts: list[str], show_progress: bool = False) -> list[list[float]]:
    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,   # unit length -> cosine similarity is a dot product
        batch_size=8,
        show_progress_bar=show_progress,
    )
    return vectors.tolist()


def embed_documents(texts: list[str], show_progress: bool = False) -> list[list[float]]:
    """Vectors for the chunks that go INTO the index."""
    return _encode([_DOC_PREFIX + text for text in texts], show_progress)


def embed_query(text: str) -> list[float]:
    """Vector for one question coming FROM the user."""
    return _encode([_QUERY_PREFIX + text])[0]
