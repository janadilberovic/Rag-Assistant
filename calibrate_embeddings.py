"""Measure the similarity scale of the current embedding model.

Permanent tool, not scaffolding. Cosine scores are not comparable across
models: bge-m3 puts unrelated Serbian sentences at ~0.28, another model may put
them at ~0.05. Re-run this after every EMBED_MODEL change and copy the numbers
into the "No absolute similarity threshold" rule in CLAUDE.md - a threshold
carried over from the previous model is silently wrong.

Add your own pairs to PAIRS: the sentences below are generic, and pairs taken
from the real documentation say more about your actual index.
"""

import sys

from src.rag.config import EMBED_MODEL
from src.rag.embedder import embed_documents

sys.stdout.reconfigure(encoding="utf-8")

# (label, sentence A, sentence B) - ordered from identical to unrelated.
PAIRS = [
    ("identično",       "Kako izgleda ER dijagram za VacaYAY?", "Kako izgleda ER dijagram za VacaYAY?"),
    ("bez dijakritike", "Šta je ER dijagram?",                  "Sta je ER dijagram?"),
    ("parafraza",       "Kako izgleda ER dijagram?",            "Kako izgleda šema baze podataka?"),
    ("ista tema",       "ER dijagram aplikacije",               "entiteti i relacije u bazi"),
    ("druga tema",      "Kako izgleda ER dijagram?",            "Koliki je budžet za marketing?"),
    ("besmislica",      "Kako izgleda ER dijagram?",            "Žuto more peva u ponedeljak."),
]


def similarity(first: str, second: str) -> float:
    """Cosine similarity; vectors are already unit length, so it is a dot product."""
    vector_a, vector_b = embed_documents([first, second])
    return sum(a * b for a, b in zip(vector_a, vector_b))


print(f"Model: {EMBED_MODEL}\n")
for label, first, second in PAIRS:
    print(f"{similarity(first, second):.3f}  {label:<16} | {first[:32]:<32} | {second[:32]}")
