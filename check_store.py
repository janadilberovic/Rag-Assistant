"""Throwaway debug entry point for store. Delete once ingest.py works.

Default run uses fake unit vectors: it checks the plumbing (ids, idempotence,
metadata, neighbours, reset) in ~2 s instead of the ~90 s bge-m3 needs.
Run with --real to load the model and check the score scale for real.
"""

import math
import sys
from pathlib import Path

from src.rag import store
from src.rag.chunker import chunk_document
from src.rag.config import DOCS_DIR
from src.rag.pdf_loader import load_pdf

sys.stdout.reconfigure(encoding="utf-8")  # Windows console defaults to cp1252

real = "--real" in sys.argv
DIM = 1024

chunks: list[dict] = []
for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
    chunks.extend(chunk_document(load_pdf(pdf_path), pdf_path.name))

if real:
    from src.rag.embedder import embed_documents, embed_query
    print(f"Ucitavam model i embedujem {len(chunks)} chunkova...")
    vectors = embed_documents([chunk["text"] for chunk in chunks], show_progress=True)
else:
    # Similarity has to DECAY smoothly with |n - m|. Flat fixtures do not work:
    # one-hot vectors leave 93 points at an identical distance and one at zero,
    # and HNSW walks greedily from neighbour to neighbour - on a plateau it has
    # no slope to follow and misses even the exact match at top_k=5, while
    # top_k=94 still ranks it first. That is the fixture failing, not the store.
    vectors = []
    for n, _ in enumerate(chunks):
        raw = [1.0 / (1.0 + abs(i - n)) for i in range(len(chunks))] + [0.0] * (DIM - len(chunks))
        norm = math.sqrt(sum(value * value for value in raw))
        vectors.append([value / norm for value in raw])
print(f"\nChunkova iz PDF-ova:  {len(chunks)}")
print(f"Zatecen indeks:       {store.count()}   <- >0 znaci da je prethodni upis prezivio")

store.upsert_chunks(chunks, vectors)
print(f"Posle 1. upserta:     {store.count()}")
store.upsert_chunks(chunks, vectors)
print(f"Posle 2. upserta:     {store.count()}   <- isto = idempotentno")

print("\n--- query ---")
if real:
    question = "Šta je ER dijagram?"
    hits = store.query(embed_query(question))
else:
    question = f"lazni vektor chunka #5 ({chunks[5]['id']})"
    hits = store.query(vectors[5])
print(f"Pitanje: {question}\n")
for hit in hits:
    print(f"  {hit['score']:.3f}  {hit['file']}, str. {hit['page']}  (seq {hit['seq']})")
    print(f"         {hit['text'][:80]}...")

if real:
    plain = store.query(embed_query("Sta je ER dijagram?"))
    same = plain[0]["id"] == hits[0]["id"]
    print(f"\nBez dijakritike prvi rezultat isti: {same}  ({plain[0]['id']})")

print("\n--- get_neighbours (oko prvog pogotka) ---")
for neighbour in store.get_neighbours(hits[0]["file"], hits[0]["seq"]):
    marker = "<--" if neighbour["id"] == hits[0]["id"] else "   "
    print(f"  seq {neighbour['seq']:>2} {marker} {neighbour['id']}")

print("\n--- sample(3) ---")
for chunk in store.sample(3):
    print(f"  {chunk['id']}  ({len(chunk['text'])} znakova)")

print("\n--- reset ---")
store.reset()
print(f"Posle reseta:         {store.count()}")
store.upsert_chunks(chunks, vectors)
print(f"Ponovni upis:         {store.count()}")
