"""(question, chunks) -> grounded answer + citations.

This is the first module where something other than our own code decides what
the output says. Everything here exists to narrow what the model is allowed to
decide down to two things: which words make up the answer, and which excerpts it
cites. The file name and the page number are never its to invent - the model
writes [2], and this file translates [2] into a citation from chunk metadata.
"""

import os
import re
import time

import httpx
from google import genai
from google.genai import errors, types

from src.rag.config import (
    GEMINI_HTTP_ATTEMPTS,
    GEMINI_MODEL,
    GEMINI_RETRY_DELAYS,
    GEMINI_TEMPERATURE,
    GEMINI_THINKING_LEVEL,
    GEMINI_TIMEOUT_MS,
    NO_ANSWER,
)

SYSTEM_PROMPT = f"""Odgovaras na pitanja iskljucivo na osnovu prilozenih odlomaka iz dokumentacije.

Pravila:
1. Koristi samo ono sto pise u odlomcima. Ne koristi znanje van njih i ne nagadjaj.
2. Ako odgovor nije u odlomcima, odgovori tacno ovom recenicom i nicim vise:
   {NO_ANSWER}
3. Posle svake tvrdnje navedi oznaku odlomka iz kog je, u obliku [1] ili [1][3].
4. Ne izmisljaj oznake - koristi samo one koje su ti date.
5. Ne navodi imena fajlova ni brojeve strana. Oznaka [n] je dovoljna.
6. Odgovaraj na srpskom, kratko i konkretno."""

_LABEL = re.compile(r"\[(\d+)\]")


class GeneratorError(Exception):
    """A failure the user should read as a sentence, never as a traceback."""

_client: genai.Client | None = None


def get_client() -> genai.Client:
    """The process-wide Gemini client. The key is read here, never stored."""
    global _client
    if _client is None:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise GeneratorError("Nema GOOGLE_API_KEY. Dodaj ga u .env fajl.")
        _client = genai.Client(
            api_key=api_key,
            # Without these the SDK retries a 504 on its own for minutes and the
            # CLI just sits there with nothing on screen.
            http_options=types.HttpOptions(
                timeout=GEMINI_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(attempts=GEMINI_HTTP_ATTEMPTS),
            ),
        )
    return _client


def _build_prompt(question: str, chunks: list[dict]) -> str:
    """Number the excerpts so the model can cite them without naming files."""
    excerpts = "\n\n".join(
        f"[{number}] {chunk['text']}" for number, chunk in enumerate(chunks, start=1)
    )
    return f"ODLOMCI:\n{excerpts}\n\nPITANJE: {question}"


def _sources_from(text: str, chunks: list[dict]) -> list[str]:
    """Citations for the labels the model actually used - in the order it used them."""
    citations: list[str] = []
    for label in _LABEL.findall(text):
        index = int(label) - 1
        if not 0 <= index < len(chunks):
            continue                 # [99] out of range: a hallucinated label, dropped
        chunk = chunks[index]
        citation = f"Izvor: {chunk['file']}, str. {chunk['page']}"
        if citation not in citations:
            citations.append(citation)   # seq 14 and seq 15 are both page 6
    return citations


# Codes worth waiting out: rate limit, overloaded model, gateway timeout. Anything
# else (400 bad request, 403 bad key, 404 dead model) will fail again identically,
# so retrying it only wastes the user's time.
_RETRYABLE = {429, 503, 504}

_MESSAGES = {
    400: "Gemini je odbio zahtev (400). Proveri model i podesavanja u config.py.",
    403: "Kljuc nije prihvacen (403). Proveri GOOGLE_API_KEY u .env.",
    429: "Gemini odbija zahteve zbog ogranicenja (429). Pokusaj za minut.",
}


def _message_for(error: errors.APIError) -> str:
    if error.code == 404:
        # Read at call time, not baked into _MESSAGES at import: a frozen f-string
        # names whatever the model was when the module loaded, which is a message
        # that points at the wrong thing - worse than a generic one.
        return f"Model {GEMINI_MODEL} nije dostupan ovom kljucu (404)."
    return _MESSAGES.get(error.code, f"Gemini nije dostupan (HTTP {error.code}).")


def _generate(prompt: str):
    """One request, waiting out rate limits and short outages."""
    # A None at the end marks the last attempt: it retries nothing, it reports.
    for delay in (*GEMINI_RETRY_DELAYS, None):
        try:
            return get_client().models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=GEMINI_TEMPERATURE,
                    thinking_config=types.ThinkingConfig(thinking_level=GEMINI_THINKING_LEVEL),
                ),
            )
        except errors.APIError as error:
            if error.code not in _RETRYABLE or delay is None:
                raise GeneratorError(_message_for(error)) from None
            print(f"Gemini je zauzet ({error.code}), cekam {delay} s...", flush=True)
            time.sleep(delay)
        except httpx.HTTPError as error:
            raise GeneratorError("Nema veze sa Gemini servisom. Proveri internet.") from None


def answer(question: str, chunks: list[dict]) -> tuple[str, list[str]]:
    """Ask Gemini the question against these excerpts. Returns (text, citations)."""
    response = _generate(_build_prompt(question, chunks))
    # response.text is Optional[str]: None when the answer was blocked or ran out
    # of output tokens. Without this, the regex below fails with a TypeError that
    # says nothing about the real cause.
    if response.text is None:
        return "Model nije vratio tekst (blokiran ili predugacak odgovor).", []

    text = response.text.strip()
    return text, _sources_from(text, chunks)
