"""Web UI: the same pipeline chat.py drives, reached over HTTP.

Nothing under src/rag/ knows this file exists. chat.py calls retrieve/expand/
answer and prints; this file calls the same three and returns JSON. The split is
the whole point of the CLI-first order: presentation changed, pipeline did not.

    python -m uvicorn server:app --port 8000

Unlike every other entry point here, this one does not end on its own: it holds
the port until Ctrl+C.
"""

import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.rag import store
from src.rag.config import (
    EMBED_MODEL,
    GEMINI_MODEL,
    GEMINI_THINKING_LEVEL,
    NO_ANSWER,
    TOP_K,
    WEB_DIR,
)
from src.rag.generator import GeneratorError, answer, get_client

# embedder and retriever are imported inside the functions that need them, for
# the same reason as in chat.py: `import sentence_transformers` alone costs 20 s
# (measured), and paying it before the two checks below means reporting a
# one-word problem 20 s after the user pressed Enter.

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

# --- startup ------------------------------------------------------------
# The cheapest check that can stop the run goes first - the same order, and the
# same two sentences, as chat.py:92-97. They run at import, not in lifespan():
# sys.exit() here prints one line and stops, while raising inside lifespan()
# gets a traceback wrapped around it, which is exactly what "no stack traces to
# the user" forbids.

if store.count() == 0:
    sys.exit("Indeks je prazan. Pokreni: python ingest.py ./docs")
try:
    get_client()             # no network here: reads the key, builds the object
except GeneratorError as error:
    sys.exit(str(error))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the embedding model once, before the port opens.

    In the endpoint instead, every question would pay it: measured, ~12-27 s of
    loading against ~4 s of actual work. Ten questions at a demo: 164 s vs 52 s.
    """
    from src.rag.embedder import get_model

    started = time.time()
    print("Ucitavam model...", end="", flush=True)
    get_model()
    print(f" {time.time() - started:.1f} s")
    yield                    # <- the server accepts requests from here on


app = FastAPI(title="RAG Asistent", lifespan=lifespan)


class Ask(BaseModel):
    """The shape of a POST /api/ask body.

    FastAPI validates against this BEFORE ask() runs: a body without `question`
    never reaches our code, it comes back as 422 naming the missing field.
    """

    question: str
    k: int = TOP_K                  # same default as chat.py's -k, same constant
    retrieval_only: bool = False    # search.py's job, reachable from the page


def _excerpt(number: int, chunk: dict) -> dict:
    """One retrieved chunk, as the page needs it.

    `number` is not decoration. generator.py numbers the excerpts with the same
    enumerate(chunks, start=1) when it builds the prompt, so a [2] written by the
    model points at the entry that carries n=2 here. Same list, same order, one
    numbering.
    """
    return {
        "n": number,
        "file": chunk["file"],
        "page": chunk["page"],
        # .get, not [...]: retriever.expand() adds neighbours, and a neighbour
        # was never ranked against the question, so it carries no score. None
        # becomes null in JSON and the page renders it without a percentage.
        "score": chunk.get("score"),
        "text": chunk["text"],
    }


@app.post("/api/ask")
def ask(body: Ask) -> dict:
    """One question: retrieve, expand, generate, return. Same three calls as chat.py."""
    from src.rag.retriever import expand, retrieve   # cached by lifespan()

    started = time.time()
    hits = retrieve(body.question, body.k)

    if body.retrieval_only:
        # retrieve() WITHOUT expand(), deliberately. Neighbours were never ranked
        # against the question and carry no score; this mode exists to show what
        # the ranking actually returned, and neighbours would blur exactly that.
        # Same thing search.py does without --expand.
        return {
            "retrieval_only": True,
            "answer": None,
            "sources": [],
            "excerpts": [_excerpt(number, hit) for number, hit in enumerate(hits, start=1)],
            "refused": False,
            "elapsed_s": round(time.time() - started, 1),
        }

    chunks = expand(hits)

    try:
        text, sources = answer(body.question, chunks)
    except GeneratorError as error:
        # Returned as 200 with an `error` field, not raised as 503: the message
        # is already a finished Serbian sentence heading for one spot on screen,
        # and a non-2xx status would give app.js a second parsing branch for it.
        return {"error": str(error)}

    return {
        "answer": text,
        "sources": sources,
        "excerpts": [_excerpt(number, chunk) for number, chunk in enumerate(chunks, start=1)],
        # Computed here, from the same constant the system prompt uses. In JS it
        # would be a third copy of that sentence, and the first reword of the
        # prompt would silently break the page - see config.py.
        "refused": text.strip() == NO_ANSWER,
        "elapsed_s": round(time.time() - started, 1),
    }


@app.get("/api/index")
def index_info() -> dict:
    """What the sidebar shows: real counts, real filenames, real model.

    Every number here is read at request time. The design mocked "412 chunkova"
    and five documents that do not exist; a demo running on invented numbers is
    worse than an ugly one.
    """
    return {
        "chunks": store.count(),
        "files": store.file_stats(),
        "pipeline": [
            f"{EMBED_MODEL} · lokalno",
            "ChromaDB · lokalno",
            f"{GEMINI_MODEL} · thinking {GEMINI_THINKING_LEVEL}",
        ],
    }


# This stays the LAST route in the file. Starlette matches routes in the order
# they were registered, and a mount on "/" matches every path there is - so the
# two routes above would be unreachable if this line moved up.
#
# html=True is what makes "/" answer with index.html instead of 404.
app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
