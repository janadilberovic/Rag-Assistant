"""Throwaway debug entry point for pdf_loader. Delete once ingest.py works."""

import sys
from pathlib import Path

from src.rag.config import DOCS_DIR
from src.rag.pdf_loader import load_folder

sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DOCS_DIR

pages = load_folder(folder)
if not pages:
    print(f"Nijedan PDF sa tekstom nije pronadjen u: {folder}")
    sys.exit(1)

for file_name, page_number, text in pages:
    print(f"--- {file_name} str.{page_number}  ({len(text)} znakova) ---")
    print(text[:200].replace("\n", " "))
    print()

print(f"Ukupno stranica sa tekstom: {len(pages)}")
