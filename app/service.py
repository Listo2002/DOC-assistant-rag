"""Orquestación del flujo RAG: ingesta y pregunta-respuesta.

Esta capa une store + ingest + retrieval + answering y es la que usan
tanto la API HTTP como el script de evaluación y los tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import answering
from .config import Settings
from .ingest import chunk_pages, extract_pages
from .retrieval import EmbeddingClient, ScoredChunk, TfidfIndex, search_embeddings
from .store import Document, Store


@dataclass
class Citation:
    document_id: int
    document_name: str
    page: int | None
    chunk_index: int
    snippet: str
    score: float


@dataclass
class AskResult:
    answer: str
    mode: str            # "extractive" | "llm" | "refusal"
    retrieval: str       # "tfidf" | "embeddings" | "none"
    confidence: float
    citations: list[Citation] = field(default_factory=list)


def ingest_document(
    store: Store, settings: Settings, filename: str, data: bytes
) -> tuple[Document, str]:
    """Extrae, trocea, (opcionalmente) embebe y persiste un documento.

    Devuelve el documento y el estado de embeddings: "stored",
    "disabled" o "failed" (si la API falla, el documento se guarda
    igualmente y funcionará con TF-IDF).
    """
    pages = extract_pages(filename, data)
    chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        from .ingest import IngestError

        raise IngestError("El documento no contiene texto aprovechable.")

    embeddings: list[list[float]] | None = None
    embedding_status = "disabled"
    if settings.embeddings_enabled:
        try:
            embeddings = EmbeddingClient(settings).embed([text for _, text in chunks])
            embedding_status = "stored"
        except Exception:
            embeddings = None
            embedding_status = "failed"

    document = store.add_document(filename, len(data), len(pages), chunks, embeddings)
    return document, embedding_status


def ask_question(
    store: Store, settings: Settings, question: str, top_k: int = 4
) -> AskResult:
    chunks = store.all_chunks()
    if not chunks:
        return AskResult(answering.REFUSAL, "refusal", "none", 0.0, [])

    results, retrieval, threshold = _retrieve(settings, chunks, question, top_k)
    confidence = results[0].score if results else 0.0
    if not results or confidence < threshold:
        return AskResult(answering.REFUSAL, "refusal", retrieval, confidence, [])

    # No citar fragmentos débiles: solo los que superan el umbral.
    results = [r for r in results if r.score >= threshold] or results[:1]

    citations = [
        Citation(
            document_id=r.chunk.document_id,
            document_name=r.chunk.document_name,
            page=r.chunk.page,
            chunk_index=r.chunk.chunk_index,
            snippet=r.chunk.text.strip().replace("\n", " ")[:320],
            score=r.score,
        )
        for r in results
    ]

    if settings.llm_enabled:
        try:
            answer = answering.llm_answer(settings, question, results)
            return AskResult(answer, "llm", retrieval, confidence, citations)
        except Exception:
            pass  # caída elegante a la respuesta extractiva

    answer = answering.extractive_answer(question, results)
    return AskResult(answer, "extractive", retrieval, confidence, citations)


def _retrieve(
    settings: Settings, chunks: list, question: str, top_k: int
) -> tuple[list[ScoredChunk], str, float]:
    """Embeddings si están activos y hay vectores; si no, TF-IDF."""
    if settings.embeddings_enabled and any(c.embedding for c in chunks):
        try:
            query_vector = EmbeddingClient(settings).embed([question])[0]
            return (
                search_embeddings(chunks, query_vector, top_k),
                "embeddings",
                settings.min_score_embedding,
            )
        except Exception:
            pass  # sin red/clave válida, TF-IDF sigue funcionando
    return TfidfIndex(chunks).search(question, top_k), "tfidf", settings.min_score_tfidf
