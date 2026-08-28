"""Text -> overlapping chunks with metadata.

No library does the work here - this is the part of the pipeline the assignment
wants visible. A chunk never spans two pages, so the page number it carries -
and therefore the citation built from it - is always exact.
"""

import re

from src.rag.config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_CHUNK_LEN

# A sentence ends at . ! or ? followed by whitespace, or at a paragraph break.
_SENTENCE_END = re.compile(r"[.!?](?=\s)|\n\n")


def _cut_point(text: str, start: int) -> int:
    """Where the chunk starting at `start` should end.

    Prefer the last sentence boundary inside the window, fall back to the last
    space, and only cut mid-word if the text offers neither.
    """
    hard_end = start + CHUNK_SIZE
    if hard_end >= len(text):
        return len(text)

    window = text[start:hard_end]
    floor = CHUNK_SIZE // 2          # never accept a cut that halves the chunk

    ends = [match.end() for match in _SENTENCE_END.finditer(window)]
    if ends and ends[-1] > floor:
        return start + ends[-1]

    space = window.rfind(" ")
    if space > floor:
        return start + space
    return hard_end


def chunk_page(text: str, page: int) -> list[dict]:
    """Split the text of ONE page into overlapping chunks."""
    chunks: list[dict] = []
    start = 0
    while start < len(text):
        end = _cut_point(text, start)
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK_LEN or (piece and not chunks):
            chunks.append({"text": piece, "page": page, "chunk_index": len(chunks)})
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return chunks


def chunk_document(pages: list[tuple[int, str]], file_name: str) -> list[dict]:
    """Chunk every page of one document and number the chunks document-wide."""
    chunks: list[dict] = []
    for page, text in pages:
        for chunk in chunk_page(text, page):
            chunk["file"] = file_name
            chunk["seq"] = len(chunks)   # neighbour lookup - crosses page borders
            chunk["id"] = f"{file_name}:{chunk['page']}:{chunk['chunk_index']}"
            chunks.append(chunk)
    return chunks
