"""Recuperación de fragmentos relevantes.

Dos motores intercambiables:
- TF-IDF + similitud coseno implementado a mano (modo por defecto,
  sin coste ni dependencias de ML). Es léxico: funciona muy bien con
  términos exactos y es totalmente explicable en una entrevista.
- Embeddings de una API compatible con OpenAI (opcional), con
  similitud coseno sobre los vectores guardados en SQLite.

La búsqueda es lineal sobre los fragmentos: correcto y simple para
miles de chunks. A mayor escala, el paso natural es pgvector/ANN.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import httpx

from .config import Settings
from .store import Chunk

STOPWORDS = {
    # español
    "a", "al", "como", "con", "cual", "cuales", "cuando", "de", "del", "donde",
    "el", "ella", "en", "es", "esa", "ese", "esta", "este", "hay", "la", "las",
    "le", "lo", "los", "me", "mi", "para", "por", "que", "se", "si", "sin",
    "sobre", "su", "sus", "te", "tu", "un", "una", "unas", "unos", "y", "o",
    "cuanto", "cuanta", "cuantos", "cuantas", "quien", "quienes",
    # inglés
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "what",
    "when", "where", "who", "how", "much", "many", "does", "do", "for", "on",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Minúsculas, sin acentos, sin stopwords; conserva números."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return [t for t in _TOKEN_RE.findall(plain) if t not in STOPWORDS and len(t) > 1]


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


class TfidfIndex:
    """Índice TF-IDF en memoria construido desde los fragmentos."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._vectors: list[dict[str, float]] = []
        doc_freq: Counter[str] = Counter()
        tokenized = [tokenize(c.text) for c in chunks]
        for tokens in tokenized:
            doc_freq.update(set(tokens))
        total = max(len(chunks), 1)
        self._idf = {
            term: math.log((1 + total) / (1 + freq)) + 1.0
            for term, freq in doc_freq.items()
        }
        for tokens in tokenized:
            self._vectors.append(self._vectorize(tokens))

    def _vectorize(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        vector = {
            term: (1 + math.log(count)) * self._idf.get(term, 1.0)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
        return {term: value / norm for term, value in vector.items()}

    def search(self, query: str, top_k: int = 4) -> list[ScoredChunk]:
        query_vector = self._vectorize(tokenize(query))
        if not query_vector:
            return []
        scored = []
        for chunk, vector in zip(self.chunks, self._vectors):
            score = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            if score > 0:
                scored.append(ScoredChunk(chunk, round(score, 4)))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a)) or 1.0
    norm_b = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (norm_a * norm_b)


class EmbeddingClient:
    """Cliente mínimo de embeddings para APIs compatibles con OpenAI."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = httpx.post(
            f"{self.settings.openai_base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.settings.openai_api_key}"},
            json={"model": self.settings.embedding_model, "input": texts},
            timeout=60,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in data]


def search_embeddings(
    chunks: list[Chunk], query_vector: list[float], top_k: int = 4
) -> list[ScoredChunk]:
    scored = [
        ScoredChunk(chunk, round(cosine(query_vector, chunk.embedding), 4))
        for chunk in chunks
        if chunk.embedding
    ]
    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:top_k]
