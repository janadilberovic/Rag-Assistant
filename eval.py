"""CLI: runs the golden set and reports metrics (Core C5).

Everything before this file answered "does it work". This file answers "is it
better than before" - the one question that cannot be answered by reading code.

    python eval.py --check            validate the set against the index, 0 API calls
    python eval.py --retrieval-only   retrieval metric only,               0 API calls
    python eval.py                    everything

The two metrics are split by COST, not by topic:

    retrieval hit rate  ->  embedding + Chroma only    ~19 x 1.1 s,  0 API calls
    trap refusal        ->  needs Gemini               ~19 x 5.5 s, 19 API calls

So --retrieval-only can be run after every CHUNK_SIZE change, for the price of
half a minute and no quota. Merged, tuning the chunker would cost 19 API calls
each time - and would therefore stop being done.
"""

import argparse
import difflib
import json
import sys
import time

from src.rag import store
from src.rag.config import (
    EVAL_K_COLUMNS,
    EVAL_MAX_K,
    EVAL_QUESTIONS,
    EVAL_SLEEP_S,
    NO_ANSWER,
    TOP_K,
)
from src.rag.generator import GeneratorError, answer, get_client

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def load_questions() -> list[dict]:
    """The golden set. encoding= is not optional: the questions carry c/c/s/z/dj."""
    with open(EVAL_QUESTIONS, encoding="utf-8") as handle:
        return json.load(handle)["questions"]


def check(questions: list[dict], inventory: dict[str, set[int]]) -> list[str]:
    """Every expected_file/expected_page must exist in the index.

    This runs before any measurement, because the failure it catches is silent:

        "SkillAtlas_Dokumentacija_za_praktikante.pdf"      <- in the JSON
        "SkillAtlas_Dokumentacija_za_praktikante (1).pdf"  <- in the index

    Four characters apart. Without this check eval.py reports 0% hit rate for
    that document, from a pipeline that is working perfectly, and the hour that
    follows is spent looking for the fault in the wrong place.
    """
    problems: list[str] = []
    for question in questions:
        if question["trap"]:
            continue                     # a trap has no expected source, by definition

        file = question["expected_file"]
        if file not in inventory:
            # get_close_matches ranks by similarity ratio - it is what turns
            # "does not exist" into "you probably meant this one".
            near = difflib.get_close_matches(file, inventory, n=1)
            hint = (f"       postoji: {near[0]!r}" if near
                    else "       u indeksu: " + ", ".join(sorted(inventory)))
            problems.append(f"  {question['id']}: expected_file {file!r} nije u indeksu\n{hint}")
            continue

        page = question["expected_page"]
        if page not in inventory[file]:
            pages = sorted(inventory[file])
            problems.append(f"  {question['id']}: strana {page} ne postoji u {file!r} "
                            f"(indeksirane su {pages[0]}-{pages[-1]})")
    return problems


def rank_of(hits: list[dict], file: str, page: int | None = None) -> int | None:
    """1-based position of the first hit from `file` (optionally that exact page).

    Position, not a boolean. "Missed at k=5" says nothing; "missed at k=5, was
    6th" says exactly what to change - and it comes free from one retrieval.
    """
    for position, hit in enumerate(hits, start=1):
        if hit["file"] == file and (page is None or hit["page"] == page):
            return position
    return None                       # not in the top EVAL_MAX_K at all


def measure_retrieval(questions: list[dict]) -> list[dict]:
    """One retrieval per question, at EVAL_MAX_K. No LLM, no API calls."""
    from src.rag.retriever import retrieve       # imported here: costs 20 s

    results = []
    for question in questions:
        if question["trap"]:
            continue                  # a trap has no expected source to rank
        hits = retrieve(question["question"], EVAL_MAX_K)
        results.append({
            "id": question["id"],
            "question": question["question"],
            "doc_rank": rank_of(hits, question["expected_file"]),
            "page_rank": rank_of(hits, question["expected_file"], question["expected_page"]),
        })
    return results


def _hit(rank: int | None, k: int) -> bool:
    return rank is not None and rank <= k


def report_retrieval(results: list[dict]) -> None:
    """Per-question table, then the summary. Both read off the same ranks."""
    columns = "".join(f"{'k=' + str(k):>6}" for k in EVAL_K_COLUMNS)
    print(f"\n{'id':<5}{'rank':>5}{columns}   pitanje")
    for row in results:
        rank = row["doc_rank"]
        marks = "".join(f"{'DA' if _hit(rank, k) else '--':>6}" for k in EVAL_K_COLUMNS)
        print(f"{row['id']:<5}{rank if rank else '-':>5}{marks}   {row['question'][:52]}")

    total = len(results)
    print()
    for k in EVAL_K_COLUMNS:
        hits = sum(1 for row in results if _hit(row["doc_rank"], k))
        print(f"hit rate (dokument) @{k:<3} {hits:>3}/{total}  {hits / total:>6.1%}")
    for k in EVAL_K_COLUMNS:
        hits = sum(1 for row in results if _hit(row["page_rank"], k))
        print(f"hit rate (strana)   @{k:<3} {hits:>3}/{total}  {hits / total:>6.1%}")


def measure_llm(questions: list[dict]) -> list[dict]:
    """Ask every question for real. Retrieval uses TOP_K, not EVAL_MAX_K.

    The point is to measure what a user actually gets from chat.py and the web
    UI. Running the LLM over 30 excerpts would score a system nobody uses.
    """
    from src.rag.retriever import expand, retrieve

    rows = []
    for index, question in enumerate(questions):
        chunks = expand(retrieve(question["question"], TOP_K))
        row = {"id": question["id"], "trap": question["trap"]}
        try:
            text, sources = answer(question["question"], chunks)
        except GeneratorError as error:
            row["error"] = str(error)
        else:
            # == over the whole stripped text, not `in`. A partial answer that
            # happens to quote the sentence would otherwise count as a refusal.
            row["refused"] = text.strip() == NO_ANSWER
            row["sources"] = len(sources)
        rows.append(row)
        print(".", end="", flush=True)          # 19 x 5.5 s is 100 s of silence
        if index < len(questions) - 1:
            time.sleep(EVAL_SLEEP_S)
    print()
    return rows


def report_llm(llm_rows: list[dict], retrieval: list[dict]) -> None:
    """Three numbers, and the one the spec does not ask for is the useful one."""
    failed = [row for row in llm_rows if "error" in row]
    if failed:
        print(f"\n{len(failed)} pitanja nije dobilo odgovor: {failed[0]['error']}")

    answered = [row for row in llm_rows if "error" not in row]
    traps = [row for row in answered if row["trap"]]
    normal = [row for row in answered if not row["trap"]]
    # PAGE rank, not document rank. Measured on q13: the mentor guide ranked 3rd,
    # so a document-level test called it "retrieved" - but the pages actually in
    # the prompt were 10 and 13, and the answer is on page 4 (page rank 11). The
    # refusal was correct, and a document-level metric would have reported it as
    # a defect. Over a 14-page PDF "the document was there" means nothing.
    rank_by_id = {row["id"]: row["page_rank"] for row in retrieval}

    refused_traps = sum(1 for row in traps if row["refused"])
    # A false refusal is NOT "the model said no". It is "the model said no while
    # the answer was in front of it" - the difference between a broken search and
    # an over-strict prompt, which is otherwise invisible.
    false_refusals = [row for row in normal
                      if row["refused"] and _hit(rank_by_id.get(row["id"]), TOP_K)]
    with_sources = sum(1 for row in normal if row["sources"] > 0)

    print()
    print(f"zamke odbijene:       {refused_traps:>3}/{len(traps)}  {refused_traps / len(traps):>6.1%}"
          f"   <- ispod 100% je najgori moguci ishod")
    print(f"lazna odbijanja:      {len(false_refusals):>3}/{len(normal)}  "
          f"{len(false_refusals) / len(normal):>6.1%}   <- tacna STRANA je bila u promptu")
    if false_refusals:
        print("                          " + ", ".join(row["id"] for row in false_refusals))
    print(f"odgovori sa izvorom:  {with_sources:>3}/{len(normal)}  {with_sources / len(normal):>6.1%}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Meri kvalitet RAG sistema na golden setu.")
    parser.add_argument("--check", action="store_true",
                        help="samo proveri set naspram indeksa i izadji")
    parser.add_argument("--retrieval-only", action="store_true",
                        help="samo retrieval metrika, bez ijednog poziva Gemini-ju")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if store.count() == 0:
        sys.exit("Indeks je prazan. Pokreni: python ingest.py ./docs")

    if not (args.check or args.retrieval_only):
        # Before the 45 s of retrieval, not after: a missing key must not cost
        # three quarters of a minute to report.
        try:
            get_client()
        except GeneratorError as error:
            sys.exit(str(error))

    questions = load_questions()
    inventory = store.files_and_pages()

    problems = check(questions, inventory)
    if problems:
        sys.exit("GRESKA u eval_questions.json:\n" + "\n".join(problems))

    traps = sum(1 for question in questions if question["trap"])
    print(f"{len(questions)} pitanja ({len(questions) - traps} obicnih, {traps} zamki), "
          f"svi izvori postoje u indeksu od {store.count()} chunkova.")

    if args.check:
        return

    retrieval = measure_retrieval(questions)
    report_retrieval(retrieval)

    if args.retrieval_only:
        return

    llm_rows = measure_llm(questions)
    report_llm(llm_rows, retrieval)


if __name__ == "__main__":
    main()
