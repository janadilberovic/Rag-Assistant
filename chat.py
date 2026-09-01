"""CLI: interactive questions over the documentation.

The last layer, and the only one a user ever sees. Every piece of work in it is
already written and verified elsewhere; what it adds is a *session* - the
embedding model is loaded once, and a temporary API failure does not throw you
out of it.

    python chat.py [-k N]
"""

import argparse
import sys
import time

from src.rag import store
from src.rag.config import TOP_K
from src.rag.generator import GeneratorError, answer, get_client

# embedder and retriever are imported inside the functions that need them, not
# here: `import sentence_transformers` alone costs 20 s (measured), and paying
# that before the empty-index and missing-key checks means reporting a one-word
# problem 31 s after the user pressed Enter.

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def positive_int(value: str) -> int:
    """argparse type: reject -k 0 with a sentence instead of an empty result."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("mora biti veci od 0")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pitanja o dokumentaciji prakse.")
    parser.add_argument("-k", type=positive_int, default=TOP_K, metavar="N",
                        help=f"koliko chunkova pretraga vraca (podrazumevano {TOP_K})")
    parser.add_argument("--context", action="store_true",
                        help="ispisi koji odlomci su poslati modelu")
    return parser.parse_args()


def warm_up() -> None:
    """Load the embedding model once, before any question is on the clock."""
    from src.rag.embedder import get_model

    print("Ucitavam model...", end="", flush=True)   # flush: Python buffers stdout
    started = time.time()
    get_model()
    print(f" {time.time() - started:.1f} s")


def ask(question: str, top_k: int, show_context: bool) -> None:
    """One question: retrieve, expand, generate, print."""
    from src.rag.retriever import expand, retrieve   # cached after warm_up()

    started = time.time()
    chunks = expand(retrieve(question, top_k))

    if show_context:
        # File and page only, never the text. The question this answers is
        # "was the right material even in there", not "what does it say" -
        # for the text there is `search.py --expand --full`. The numbering is
        # the same one the model sees, so [2] in the answer points at line [2].
        print()
        for number, chunk in enumerate(chunks, start=1):
            print(f"    [{number}] {chunk['file']}, str. {chunk['page']}")

    try:
        text, sources = answer(question, chunks)
    except GeneratorError as error:
        # Caught around ONE question, not around the session. A 429 already cost
        # up to 65 s of waiting; it must not also cost the 27 s of model loading.
        # Only GeneratorError - catching Exception here would dress a real bug in
        # our code up as a polite Serbian sentence.
        print(f"\n{error}")
        return

    print(f"\n{text}\n")
    for source in sources:     # empty on a refusal, so no dangling "Izvori:" header
        print(source)
    print(f"\n({time.time() - started:.1f} s)")


def main() -> None:
    args = parse_args()

    # The cheapest check that can stop the run goes first. Both of these would
    # otherwise be reported after 27 s spent loading a model nobody gets to use.
    if store.count() == 0:
        sys.exit("Indeks je prazan. Pokreni: python ingest.py ./docs")
    try:
        get_client()           # no network here: reads the key, builds the object
    except GeneratorError as error:
        sys.exit(str(error))

    warm_up()
    print("Pitanje po pitanje. Prazan red ili 'exit' za kraj.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            question = ""
        if not question or question in {"izlaz", "exit", "quit"}:
            print("\nDovidjenja.")
            return
        ask(question, args.k, args.context)


if __name__ == "__main__":
    main()
