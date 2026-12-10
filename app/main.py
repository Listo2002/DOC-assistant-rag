"""API HTTP con FastAPI y página estática.

Endpoints:
    GET    /health
    GET    /stats
    POST   /documents            (multipart, campo "file")
    GET    /documents
    DELETE /documents/{id}
    POST   /ask                  {"question": "...", "top_k": 4}
    GET    /                     interfaz web
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .config import Settings
from .ingest import IngestError
from .service import ask_question, ingest_document
from .store import Store

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    store = Store(settings.db_path)
    app = FastAPI(
        title="Asistente de documentos (RAG)",
        description="Pregunta a tus PDF/TXT/MD y recibe respuestas con citas. "
        "Modo local TF-IDF sin coste; embeddings/LLM opcionales por entorno.",
        version="0.1.0",
    )
    app.state.settings = settings
    app.state.store = store

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "retrieval_default": "embeddings" if settings.embeddings_enabled else "tfidf",
            "llm_enabled": settings.llm_enabled,
        }

    @app.get("/stats")
    def stats() -> dict:
        return store.stats()

    @app.post("/documents", status_code=201)
    async def upload_document(file: UploadFile = File(...)) -> dict:
        data = await file.read()
        max_bytes = int(settings.max_upload_mb * 1024 * 1024)
        if len(data) == 0:
            raise HTTPException(400, "El archivo está vacío.")
        if len(data) > max_bytes:
            raise HTTPException(
                413, f"El archivo supera el límite de {settings.max_upload_mb:g} MB."
            )
        try:
            document, embedding_status = ingest_document(
                store, settings, file.filename or "documento", data
            )
        except IngestError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {**asdict(document), "embeddings": embedding_status}

    @app.get("/documents")
    def list_documents() -> list[dict]:
        return [asdict(doc) for doc in store.list_documents()]

    @app.delete("/documents/{document_id}", status_code=204)
    def delete_document(document_id: int) -> Response:
        if not store.delete_document(document_id):
            raise HTTPException(404, "Documento no encontrado.")
        return Response(status_code=204)

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        result = ask_question(store, settings, request.question, request.top_k)
        return asdict(result)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
