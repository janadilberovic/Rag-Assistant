"""Throwaway debug entry point for embedder. Delete once search.py works."""

import sys
import time

from src.rag.config import EMBED_MODEL
from src.rag.embedder import embed_documents, embed_query, get_model

sys.stdout.reconfigure(encoding="utf-8")

print(f"Ucitavam model {EMBED_MODEL} (prvi put: skidanje ~2 GB)...")
started = time.time()
get_model()
print(f"Model ucitan za {time.time() - started:.1f} s\n")

sentences = [
    "Kako izgleda ER dijagram za VacaYAY?",
    "Sema baze podataka i entiteti aplikacije.",
    "Koliki je budzet za marketing?",
]

vectors = embed_documents(sentences)
print(f"Broj vektora: {len(vectors)}, dimenzija: {len(vectors[0])}")
print(f"Prvih 5 brojeva prvog vektora: {[round(x, 3) for x in vectors[0][:5]]}\n")

question = embed_query("kako izgleda er dijagram")
print(f"Pitanje: 'kako izgleda er dijagram'  (bez dijakritike, mala slova)\n")
for sentence, vector in zip(sentences, vectors):
    similarity = sum(a * b for a, b in zip(question, vector))
    print(f"  {similarity:.3f}  {sentence}")

started = time.time()
embed_query("koliko traje projekat")
print(f"\nJedno pitanje se embeduje za {time.time() - started:.2f} s")
