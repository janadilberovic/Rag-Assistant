# CLAUDE.md

RAG Onboarding Assistant — a chatbot that answers questions about the internship
documentation (PDFs, in Serbian) and cites the source (file + page).
Requirements: `Final_Project_RAG_Onboarding_Assistant.pdf`. The acceptance
criteria (Given/When/Then) are fixed; the tech stack and the approach in it are a
**proposal**. A better solution wins — propose it, name its cost, and say what it
replaces. Never defend a design with "the spec says so" alone.

## Project rules

- **Language:** Python 3.11+. Code, identifiers and commit messages in English;
  user-facing CLI/UI strings and answers in Serbian.
- **No RAG frameworks.** LangChain / LlamaIndex are forbidden by the assignment.
  Chunking, retrieval and prompt assembly are hand-written — the point is to see
  the mechanics. `sentence-transformers`, `chromadb`, `pymupdf` are fine.
- **Everything local and free.** Embeddings + vector DB run on this machine;
  the LLM goes through the Gemini free tier. Total cost must stay $0.
- **Secrets:** `GOOGLE_API_KEY` lives in `.env`, which is git-ignored. Never
  hardcode a key, never print it, never commit it.
- **Scope discipline (5 days):** no auth, no deployment, no multi-tenancy, no
  fine-tuning, no agentic RAG. Do the Core items first, all of them, then pick
  *one* Advanced item.

## Tech stack

| Layer | Choice |
|---|---|
| PDF parsing | `pymupdf` — text + page numbers (`import pymupdf`; the old `import fitz` is deprecated) |
| Chunking | hand-written, ~30 lines |
| Embeddings | `BAAI/bge-m3` via `sentence-transformers` (fallback: `intfloat/multilingual-e5-base`) |
| Vector DB | ChromaDB, persistent local client in `./chroma_db` |
| LLM | Gemini `gemini-3.5-flash-lite` via `google-genai`. **Not** the spec's `gemini-2.5-flash` — `generateContent` on it returns `404 ... no longer available to new users`. Measured on the real 13-excerpt prompt: `gemini-3.5-flash` 8.5–14.6 s, `gemini-3.5-flash-lite` 0.8–1.4 s, identical answers and citations, trap refused by both. `gemini-flash-latest` is rejected on top of that: a moving alias makes eval runs incomparable across weeks. Thinking is set via `thinking_level`, not `thinking_budget` — the budget form returns `400 INVALID_ARGUMENT` on lite. |
| UI | CLI first; Streamlit only as an Advanced item |

## Layout

```
docs/                 source PDFs (git-ignored, not committed)
chroma_db/            persisted vector index (git-ignored)
src/rag/
  config.py           all constants: model names, CHUNK_SIZE, TOP_K, paths
  pdf_loader.py       PDF -> [(page_number, text)]
  chunker.py          text -> chunks with overlap
  embedder.py         load model once, encode(texts) -> vectors
  store.py            ChromaDB wrapper: upsert / query / reset / sample
  retriever.py        question -> top-k chunks with score + metadata
  generator.py        (question, chunks) -> answer + sources
ingest.py             CLI: python ingest.py ./docs [--reset] [--inspect N]
search.py             CLI: retrieval only, no LLM
chat.py               CLI: interactive loop
eval.py               CLI: runs eval_questions.json, prints metrics
eval_questions.json   golden set: >=15 questions, >=3 traps
calibrate_embeddings.py   measures the similarity scale of EMBED_MODEL; re-run
                      after any model change and update the measured numbers below
```

## Non-negotiable behaviours

- **Idempotent ingest.** Re-running `ingest.py` on the same folder must not
  duplicate chunks — stable chunk ID `f"{filename}:{page}:{chunk_index}"`, upsert
  by that ID (or `--reset` to drop the collection first).
- **Grounded answers only.** The system prompt restricts the model to the supplied
  excerpts. If the answer is not in them, the answer is an explicit "nije u
  dokumentaciji" — never a guess. Trap questions in the eval set exist to catch this.
- **Every answer carries sources** in the form `Izvor: <file>.pdf, str. <page>`.
- **Diacritic-insensitive search.** Measured on bge-m3: "Šta je ER dijagram?" vs
  "Sta je ER dijagram?" scores 0.990, so vector search already satisfies this and
  needs no normalization. Strip č/ć/š/ž/đ only in the keyword/BM25 path, if one is
  added — there the comparison is letter by letter.
- **No absolute similarity threshold.** Measured scale for bge-m3 on Serbian:
  identical 1.00, paraphrase 0.51, same topic 0.46, unrelated 0.35, nonsense 0.28.
  The floor is ~0.28, not 0, so the usual "0.6 = relevant" cutoff would reject
  valid paraphrases. Rank by score, hand top-k to the LLM, and let the grounding
  prompt decide. Any threshold must be measured on the eval set first.
- **Retrieval is debuggable on its own.** `search.py` must work with the LLM
  completely out of the picture; `ingest.py --inspect N` prints N random chunks with
  metadata.
- **UTF-8 output, always.** Windows consoles default to cp1252, which has no
  `č/ć/š/ž/đ` — a Serbian answer crashes `print` with `UnicodeEncodeError`, and
  the traceback points at the print, not the cause. Every entry point starts with
  `sys.stdout.reconfigure(encoding="utf-8")`. Files are read/written with an
  explicit `encoding="utf-8"`.
- **No stack traces to the user.** Empty index, missing API key, HTTP 429 —
  each produces a plain Serbian sentence explaining what to do.
- **Rate limits are real.** Gemini free tier is ~5–15 req/min. The 429 retry lives
  in `generator.py`, not in `eval.py` — otherwise `chat.py` has to reimplement it.
  `eval.py` additionally sleeps between questions.
- **Always pass `http_options` to the Gemini client.** Without an explicit
  `timeout` and `retry_options`, the SDK's own `tenacity` loop sits silently on a
  504: measured, one call ran past 2.5 minutes. 503 `UNAVAILABLE` also happens in
  practice — it was hit during development, so `ServerError` is retried too.
- **Latency budget:** a typical question answers in < 15 s. The embedding model is
  loaded once per process, never per query.

## Definition of done for a Core item

The matching Given/When/Then in the PDF spec passes when run by hand, and the
command prints something a human can read (ingest prints doc count, chunk count,
average chunk length).

## How to explain code (non-negotiable)

The author is writing Python for the first time and has never built an LLM/RAG
system before. After writing or changing **any** code, explain it — unprompted,
in the same response, before moving on to the next task.

An explanation is not a summary of what the code does. It contains, in this order:

- **Walkthrough in execution order**, block by block, with the concrete values
  that actually flow through on the first run (`page=3`, `len(chunks)=47`), not
  abstract descriptions.
- **Every Python construct that has no direct C#/Java/TS equivalent**, named and
  translated in one line: list comprehension, `with`, decorator, generator,
  slicing, `*args`/`**kwargs`, `__init__.py`, f-string, type hints, `None` vs
  `null`, `if __name__ == "__main__"`, module-level code. Assume nothing is
  known — a term explained yesterday gets its one line again today.
- **Why this way**: one rejected alternative and its concrete cost.
- **How to see it work**: the exact command to run and the exact output expected.
- **Where it breaks**: the most likely error message and what causes it.

When a design decision comes up, say what you would do differently from the
spec's proposal and why, with the cost. Prefer a switch in `config.py` over a
decision fixed in time: a flag can be measured both ways on the eval set, a
calendar decision cannot.

Hard limits:

- Never write more than ~60 lines of code without stopping to explain them.
- Never introduce a new library call without saying what the library does with it.
- No "as mentioned above" — explain at the point of first appearance.

Style follows the `plan-objasnjen` skill: example before rule, one thought per
paragraph, ASCII diagram for any flow or ordering, consequences quantified with
a number. Explanations in Serbian; code, identifiers and comments in English.
