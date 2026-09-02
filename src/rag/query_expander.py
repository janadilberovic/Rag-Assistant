
from google.genai import types

from src.rag.config import (
    GEMINI_MODEL,
    GEMINI_TEMPERATURE,
    GEMINI_THINKING_LEVEL,
)
from src.rag.generator import get_client


EXPANSION_PROMPT = """Tvoj zadatak je da poboljsas pitanje za semanticku pretragu dokumentacije.

Generisi tacno 3 alternativne formulacije korisnickog pitanja.

Pravila:
- Ne odgovaraj na pitanje.
- Ne dodaj konkretne cinjenice ili odgovore kojih nema u pitanju.
- Koristi sinonime i povezane tehnicke termine.
- Sacuvaj isto znacenje pitanja.
- Formulacije neka budu kratke.
- Vrati samo 3 reda, bez numeracije.
"""


def expand_query(question: str) -> list[str]:
    response = get_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=f"{EXPANSION_PROMPT}\n\nPitanje: {question}",
        config=types.GenerateContentConfig(
            temperature=GEMINI_TEMPERATURE,
            thinking_config=types.ThinkingConfig(
                thinking_level=GEMINI_THINKING_LEVEL
            ),
        ),
    )

    if not response.text:
        return [question]

    alternatives = [
        line.strip()
        for line in response.text.splitlines()
        if line.strip()
    ]

    # original uvek ostaje prvi
    return [question] + alternatives[:3]