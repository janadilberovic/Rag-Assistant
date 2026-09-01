"""CLI: a folder of PDFs -> the vector index.

Glue only. Every piece of real work lives in src/rag/; this file puts the pieces
in order, prints what happened, and turns failures into Serbian sentences
instead of stack traces.

    python ingest.py ./docs [--reset] [--inspect N]
"""

import argparse
import sys
import time
from pathlib import Path

from src.rag import store
from src.rag.chunker import chunk_document
from src.rag.config import DOCS_DIR
from src.rag.embedder import embed_documents
from src.rag.pdf_loader import load_pdf

# Windows consoles default to cp1252, which has no č/ć/š/ž/đ. Both streams:
# error messages go to stderr, and a crash there hides the real cause.
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Indeksira PDF-ove iz foldera u ChromaDB.")
    parser.add_argument("folder", nargs="?", type=Path, default=DOCS_DIR,
                        help=f"folder sa PDF-ovima (podrazumevano: {DOCS_DIR})")
    parser.add_argument("--reset", action="store_true",
                        help="obrisi indeks pre upisa")
    parser.add_argument("--inspect", type=int, metavar="N",
                        help="ispisi N nasumicnih chunkova iz indeksa i izadji")
    return parser.parse_args()


def ingest(folder: Path, reset: bool) -> None:
    """Parse, chunk, embed and index every PDF in `folder`."""
    if not folder.is_dir():
        sys.exit(f"Folder '{folder}' ne postoji.")

    pdf_paths = sorted(folder.glob("*.pdf"))
    if not pdf_paths:
        sys.exit(f"U folderu '{folder}' nema nijednog PDF-a.")

    if reset:
        before = store.count()
        store.reset()
        print(f"Indeks obrisan (bilo {before} chunkova).\n")

    started = time.time()
    lengths: list[int] = []

    for number, pdf_path in enumerate(pdf_paths, start=1):
        pages = load_pdf(pdf_path)
        chunks = chunk_document(pages, pdf_path.name)
        # One document at a time: the first line reaches the screen in seconds
        # instead of after the whole corpus, and memory stays bounded by the
        # largest PDF rather than by the collection.
        vectors = embed_documents([chunk["text"] for chunk in chunks], show_progress=True)
        store.upsert_chunks(chunks, vectors)
        lengths.extend(len(chunk["text"]) for chunk in chunks)
        print(f"[{number}/{len(pdf_paths)}] {pdf_path.name}: "
              f"{len(pages)} strana -> {len(chunks)} chunkova")

    print(f"\nDokumenata:             {len(pdf_paths)}")
    print(f"Chunkova:               {len(lengths)}")
    print(f"Prosecna duzina chunka: {sum(lengths) // len(lengths)} znakova")
    print(f"Ukupno u indeksu:       {store.count()}   <- isto pri ponovnom pokretanju")
    print(f"Vreme:                  {time.time() - started:.1f} s")


def inspect(how_many: int) -> None:
    """Print `how_many` random chunks with their metadata, and change nothing.

    The whole chunk text, not a 70-character preview: the question this answers
    is "is a chunk readable to a human", which a snippet cannot show.
    """
    if store.count() == 0:
        sys.exit("Indeks je prazan. Pokreni: python ingest.py ./docs")

    for chunk in store.sample(how_many):
        print(f"--- {chunk['file']}, str. {chunk['page']} "
              f"(chunk {chunk['chunk_index']}, seq {chunk['seq']}, "
              f"{len(chunk['text'])} znakova)")
        print(chunk["text"])
        print()


def main() -> None:
    args = parse_args()
    # `is not None`, not a plain truth test: --inspect 0 is falsy but was
    # still asked for, and silently ingesting instead would be a surprise.
    if args.inspect is not None:
        inspect(args.inspect)
        return
    try:
        ingest(args.folder, args.reset)
    except KeyboardInterrupt:
        # Embedding takes ~1.5 min, so Ctrl+C is expected input, not a defect.
        sys.exit("\nPrekinuto.")


if __name__ == "__main__":
    main()
