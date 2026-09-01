"""CLI: retrieval only, no LLM.

The point of this file is to answer one question - "did search find the right
material at all?" - with Gemini completely out of the picture. When chat.py
later returns a bad answer, this is what separates "retrieval missed" from
"the model or the prompt is at fault".

    python search.py "Šta je ER dijagram za VacaYAY?" [-k N] [--expand] [--full]
"""

import argparse
import sys
import time

from src.rag import store
from src.rag.config import NEIGHBOUR_EXPANSION, TOP_K

# embedder and retriever are imported inside the functions that need them:
# `import sentence_transformers` alone costs 20 s (measured), and paying it
# before the empty-index check means reporting a one-line problem 25 s late.

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PREVIEW = 200


def positive_int(value: str) -> int:
    """argparse type: reject -k 0 with a sentence instead of an empty result."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("mora biti veci od 0")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pretraga indeksa, bez LLM-a.")
    parser.add_argument("question", nargs="?", help="pitanje; bez njega se otvara petlja")
    parser.add_argument("-k", type=positive_int, default=TOP_K, metavar="N",
                        help=f"koliko rezultata (podrazumevano {TOP_K})")
    parser.add_argument("--expand", action="store_true",
                        help="dodaj susedne chunkove - ono sto bi LLM zaista video")
    parser.add_argument("--full", action="store_true",
                        help="ceo tekst chunka umesto odsecka")
    return parser.parse_args()


def warm_up() -> None:
    """Load the model before any clock starts.

    Two reasons. It costs ~27 s cold, and 27 s of a silent terminal is
    indistinguishable from a hung program. And with the load outside show(),
    the time it reports is the search itself, not the startup.
    """
    from src.rag.embedder import get_model

    print("Ucitavam model...", end="", flush=True)   # flush: Python buffers stdout
    started = time.time()
    get_model()
    print(f" {time.time() - started:.1f} s")


def show(question: str, top_k: int, with_neighbours: bool, full: bool) -> None:
    """Run one question and print the ranked results."""
    from src.rag.retriever import expand, retrieve   # cached after warm_up()

    if with_neighbours and not NEIGHBOUR_EXPANSION:
        print("(sirenje je iskljuceno: NEIGHBOUR_EXPANSION u config.py)")
    started = time.time()
    hits = retrieve(question, top_k)
    chunks = expand(hits) if with_neighbours else hits
    elapsed = time.time() - started

    hit_ids = {hit["id"] for hit in hits}
    print(f"\nPitanje: {question}\n")
    for position, chunk in enumerate(chunks, start=1):
        # A neighbour has no score, so the column shows what it actually is.
        label = f"{chunk['score']:.3f}" if chunk["id"] in hit_ids else " sused"
        print(f"{position:>2}. {label}  {chunk['file']}, str. {chunk['page']}   (seq {chunk['seq']})")
        text = chunk["text"] if full else chunk["text"][:PREVIEW] + "..."
        print(f"    {text}\n")
    print(f"({len(chunks)} rezultata, {elapsed:.1f} s)")


def ask_repeatedly(top_k: int, with_neighbours: bool, full: bool) -> None:
    """Question after question in ONE process, so the model loads once.

    Measured: 26.5 s to load, 1.1 s per question. Ten questions as ten
    separate commands cost 276 s; the same ten here cost 37 s.
    """
    print("Pitanje po pitanje. Prazan red ili 'izlaz' za kraj.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            question = ""          # Ctrl+D and Ctrl+C are ways to leave, not faults
        if not question or question in {"izlaz", "exit", "quit"}:
            print("\nDovidjenja.")
            return
        show(question, top_k, with_neighbours, full)


def main() -> None:
    args = parse_args()
    if store.count() == 0:
        sys.exit("Indeks je prazan. Pokreni: python ingest.py ./docs")

    warm_up()
    if args.question:
        show(args.question, args.k, args.expand, args.full)
    else:
        ask_repeatedly(args.k, args.expand, args.full)


if __name__ == "__main__":
    main()
