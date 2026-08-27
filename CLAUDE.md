# CLAUDE.md

RAG Onboarding Assistant — a chatbot that answers questions about the internship
documentation (PDFs, in Serbian) and cites the source (file + page).
Source of truth for requirements: `Final_Project_RAG_Onboarding_Assistant.pdf`.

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
| LLM | Gemini `gemini-2.5-flash` via `google-genai` |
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
```

## Non-negotiable behaviours

- **Idempotent ingest.** Re-running `ingest.py` on the same folder must not
  duplicate chunks — stable chunk ID `f"{filename}:{page}:{chunk_index}"`, upsert
  by that ID (or `--reset` to drop the collection first).
- **Grounded answers only.** The system prompt restricts the model to the supplied
  excerpts. If the answer is not in them, the answer is an explicit "nije u
  dokumentaciji" — never a guess. Trap questions in the eval set exist to catch this.
- **Every answer carries sources** in the form `Izvor: <file>.pdf, str. <page>`.
- **Diacritic-insensitive search.** "kako izgleda er dijagram" and "kako izgleda ER
  dijagram" must retrieve the same material — normalize the query (and text used for
  keyword matching) by stripping č/ć/š/ž/đ before comparison.
- **Retrieval is debuggable on its own.** `search.py` must work with the LLM
  completely out of the picture; `ingest.py --inspect N` prints N random chunks with
  metadata.
- **No stack traces to the user.** Empty index, missing API key, HTTP 429 —
  each produces a plain Serbian sentence explaining what to do.
- **Rate limits are real.** Gemini free tier is ~5–15 req/min. `eval.py` sleeps
  between questions and retries on 429 with backoff.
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

Hard limits:

- Never write more than ~60 lines of code without stopping to explain them.
- Never introduce a new library call without saying what the library does with it.
- No "as mentioned above" — explain at the point of first appearance.

Style follows the `plan-objasnjen` skill: example before rule, one thought per
paragraph, ASCII diagram for any flow or ordering, consequences quantified with
a number. Explanations in Serbian; code, identifiers and comments in English.
