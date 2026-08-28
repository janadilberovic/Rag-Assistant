"""Central configuration.

Every tunable constant lives here and nowhere else. Changing a value here must
be enough to change the behaviour of the whole pipeline.
"""

from pathlib import Path

# --- paths -------------------------------------------------------------
# config.py sits in <root>/src/rag/, so the root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "docs"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# --- chunking ----------------------------------------------------------
CHUNK_SIZE = 900        # target characters per chunk
CHUNK_OVERLAP = 150     # characters shared with the previous chunk
MIN_CHUNK_LEN = 100     # drop trailing scraps shorter than this

# --- embeddings --------------------------------------------------------
EMBED_MODEL = "BAAI/bge-m3"
# Fallback if bge-m3 is too slow on this machine (re-ingest required):
# EMBED_MODEL = "intfloat/multilingual-e5-base"

# --- vector store / retrieval ------------------------------------------
COLLECTION_NAME = "docs"
TOP_K = 5

# Neighbour expansion: after retrieval, also pull the chunks immediately before
# and after each hit (by `seq`) so a thought split across a chunk border stays
# whole. A flag, not a milestone - eval.py can measure it both ways.
NEIGHBOUR_EXPANSION = True
NEIGHBOUR_WINDOW = 1    # how many chunks to take on each side

# --- LLM ---------------------------------------------------------------
GEMINI_MODEL = "gemini-2.5-flash"
