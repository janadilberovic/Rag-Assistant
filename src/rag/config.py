"""Central configuration.

Every tunable constant lives here and nowhere else. Changing a value here must
be enough to change the behaviour of the whole pipeline.
"""

from pathlib import Path

from dotenv import load_dotenv

# --- paths -------------------------------------------------------------
# config.py sits in <root>/src/rag/, so the root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "docs"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
# Absolute for the same reason as CHROMA_DIR, but it bites harder here: uvicorn
# is routinely started from another folder, and a relative "web" would then be
# resolved against that folder and raise at import time.
#
# Everything in this folder is public - server.py serves it verbatim. The
# .dc.html design canvas therefore lives in <root>/design/, NOT in here: it is a
# reference with mock text in it, and a single guessed URL would demo it.
WEB_DIR = PROJECT_ROOT / "web"

# GOOGLE_API_KEY lands in os.environ here, once, for every entry point. The key
# itself deliberately does NOT become a constant in this file - a constant ends
# up printed by some future --debug flag; os.environ.get() at the call site does
# not. An absolute path so it works no matter which folder you run from.
load_dotenv(PROJECT_ROOT / ".env")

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
# NOT gemini-2.5-flash from the spec: generateContent on it returns
# "404 ... no longer available to new users" for this key. Measured on the real
# 13-excerpt prompt, three questions each:
#     gemini-3.5-flash       8.5 - 14.6 s     <- 14.6 s leaves ~0 s of the budget
#     gemini-3.5-flash-lite  0.8 -  1.4 s
# Identical answers, identical citations, trap refused by both. Lite wins on
# latency by 10x; eval.py measures whether it also holds on 15 questions.
GEMINI_MODEL = "gemini-3.5-flash-lite"

# 0.0, not 0.7: eval.py has to be repeatable. If the same golden set can score
# 73% one run and 80% the next, a change in the number stops meaning a change in
# the system.
GEMINI_TEMPERATURE = 0.0


# Gemini 3 models think before answering by default, and those tokens cost
# latency against the 15 s budget. Extracting an answer from supplied excerpts is
# not a reasoning-chain task; measured, thinking changed the answers not at all
# and the latency by ~40%. A switch, not a verdict: "high" restores it.
# thinking_level, not thinking_budget - flash-lite rejects the budget form with
# 400 INVALID_ARGUMENT, while thinking_level works on both flash and lite.
GEMINI_THINKING_LEVEL = "low"

# Without an explicit timeout the SDK's own retry loop sits on a 504 for minutes:
# measured, a single hung call ran past 2.5 min before the tool killed it. Two
# attempts, then our own message.
GEMINI_TIMEOUT_MS = 30000
GEMINI_HTTP_ATTEMPTS = 2

# Waits after a 429/503/504, in seconds: four attempts, 65 s of patience in the
# worst case. Rising, not three flat 5 s tries - the free-tier quota resets per
# minute, so three quick retries burn out inside the same minute and all fail.
GEMINI_RETRY_DELAYS = (5, 15, 45)

# The refusal sentence has TWO readers: the system prompt orders the model to
# produce it, and eval.py checks for it to score the trap questions. As a literal
# in both places, the first reword of the prompt silently drops the trap metric
# to 0% while eval.py reports hallucination - from a system that works.
NO_ANSWER = "Odgovor nije u dokumentaciji."

# --- evaluation --------------------------------------------------------
EVAL_QUESTIONS = PROJECT_ROOT / "eval_questions.json"

# One retrieval per question at the widest k, then read the RANK of the hit.
# Retrieving separately for k=5, 10 and 20 would embed the same question three
# times - 57 embeddings instead of 19, for numbers that are already in the
# ranking. The rank is also a diagnosis: "missed at 5, was 6th" says what to do.
EVAL_MAX_K = 30
EVAL_K_COLUMNS = (5, 10, 20)

# Free tier is 5-15 requests per minute and the set is 22 questions, so the run
# has to pace itself: 4 s puts it at ~15/min. The 429 retry itself is NOT here -
# it lives in generator.py, so chat.py and server.py get it too.
EVAL_SLEEP_S = 4
# --- query expansion ---------------------------------------------------

QUERY_EXPANSION = True
QUERY_EXPANSION_COUNT = 3
QUERY_EXPANSION_CANDIDATE_MULTIPLIER = 2