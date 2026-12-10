"""Generación de la respuesta a partir de los fragmentos recuperados.

Sin clave de LLM: respuesta extractiva — selecciona las frases de los
fragmentos que mejor responden a la pregunta y las presenta con citas.
No inventa nada: cada frase sale literal de un documento.

Con LLM (API compatible con OpenAI): se le pasa solo el contexto
recuperado y se le instruye responder únicamente desde ahí, citando
las fuentes como [1], [2]... Si la API falla, se cae a la extractiva.
"""

from __future__ import annotations

import re

import httpx

from .config import Settings
from .retrieval import ScoredChunk, tokenize

REFUSAL = (
    "No consta en los documentos subidos información suficiente para "
    "responder a esa pregunta. Prueba a reformularla o sube el documento "
    "que la contenga."
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def extractive_answer(question: str, results: list[ScoredChunk], max_sentences: int = 3) -> str:
    """Compone una respuesta con las frases más relevantes, citadas."""
    query_terms = set(tokenize(question))
    candidates: list[tuple[float, int, str]] = []
    for position, result in enumerate(results, start=1):
        for sentence in _SENTENCE_RE.split(result.chunk.text.replace("\n", " ")):
            sentence = sentence.strip().lstrip("#").strip()
            if len(sentence) < 25:
                continue
            terms = set(tokenize(sentence))
            overlap = len(query_terms & terms)
            if overlap == 0:
                continue
            # Pondera por relevancia del fragmento y cobertura de la pregunta.
            score = result.score + overlap / max(len(query_terms), 1)
            candidates.append((score, position, sentence))

    if not candidates:
        excerpt = results[0].chunk.text.strip().replace("\n", " ")[:400]
        return f"Según los documentos, el fragmento más relevante dice: «{excerpt}…» [1]"

    candidates.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[int, str]] = []
    seen: set[str] = set()
    for _, position, sentence in candidates:
        key = sentence[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        chosen.append((position, sentence))
        if len(chosen) >= max_sentences:
            break

    parts = [f"{sentence} [{position}]" for position, sentence in chosen]
    return "Según los documentos subidos: " + " ".join(parts)


def llm_answer(settings: Settings, question: str, results: list[ScoredChunk]) -> str:
    """Respuesta generativa restringida al contexto recuperado."""
    context_blocks = []
    for position, result in enumerate(results, start=1):
        chunk = result.chunk
        origin = chunk.document_name + (f", página {chunk.page}" if chunk.page else "")
        context_blocks.append(f"[{position}] ({origin})\n{chunk.text}")
    context = "\n\n".join(context_blocks)

    response = httpx.post(
        f"{settings.openai_base_url}/chat/completions",
        headers={"Authorization": f"Bearer {settings.openai_api_key}"},
        json={
            "model": settings.llm_model,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente que responde SOLO con la información del "
                        "contexto proporcionado. Cita cada afirmación con su fuente "
                        "como [1], [2]. Si el contexto no contiene la respuesta, "
                        "di exactamente que no consta en los documentos. No inventes datos."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Contexto:\n{context}\n\nPregunta: {question}",
                },
            ],
        },
        timeout=90,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()
