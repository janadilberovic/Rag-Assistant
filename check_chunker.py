"""Throwaway debug entry point for chunker. Delete once ingest.py works."""

import sys
from pathlib import Path

from src.rag.chunker import chunk_document
from src.rag.config import DOCS_DIR
from src.rag.pdf_loader import load_pdf

sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS_DIR

for pdf_path in sorted(folder.glob("*.pdf")):
    pages = load_pdf(pdf_path)
    chunks = chunk_document(pages, pdf_path.name)
    lengths = [len(c["text"]) for c in chunks]

    print(f"\n=== {pdf_path.name}: {len(pages)} strana -> {len(chunks)} chunkova ===")
    print(f"duzina: min {min(lengths)}, prosek {sum(lengths) // len(lengths)}, max {max(lengths)}\n")

    for chunk in chunks:
        print(f"[seq {chunk['seq']:>2}] {chunk['id']}  ({len(chunk['text'])} znakova)")
        print(f"    pocetak: {chunk['text'][:70]}...")
        print(f"    kraj:    ...{chunk['text'][-70:]}")
