#Text -> vectors.
#The model is loaded once per process and cached.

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
