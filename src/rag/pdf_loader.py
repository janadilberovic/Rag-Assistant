"""PDF -> [(page_number, text)].

This module knows about PDFs and nothing else: no chunking, no embeddings,
no printing. Page numbers are 1-based because they end up in user-facing
citations ("str. 3").
"""

import re
from pathlib import Path

import pymupdf


def clean_text(text: str) -> str:
    """Turn raw PDF text into readable paragraphs."""
    text = text.replace("\u00ad", "")                # invisible soft hyphens (sf is invisible character wich pdf uses for word refraction)
    text = re.sub(r"-\n(\w)", r"\1", text)           # re-join words split by a line break
    text = re.sub(r"\n{2,}", "\n\n", text)           # keep paragraph breaks as-is
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)     # a lone line break is just a space
    text = re.sub(r"[ \t]{2,}", " ", text)           # collapse runs of spaces
    return text.strip()


def load_pdf(path: Path) -> list[tuple[int, str]]: 
    """Return [(page_number, text)] for one PDF; empty pages are skipped."""
    pages: list[tuple[int, str]] = [] #an empty list of tuples with info of page number and text 
    with pymupdf.open(path) as document:
        for index, page in enumerate(document): #index is page number
            text = clean_text(page.get_text())
            if text:
                pages.append((index + 1, text))
    return pages


def load_folder(folder: Path) -> list[tuple[str, int, str]]:
    """Return [(file_name, page_number, text)] for every PDF in a folder."""
    results: list[tuple[str, int, str]] = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        for page_number, text in load_pdf(pdf_path):
            results.append((pdf_path.name, page_number, text))
    return results
