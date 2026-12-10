"""Ingesta: extracción de texto (PDF/TXT/MD) y troceado con solape.

Cada fragmento conserva su página de origen para poder citarla en la
respuesta. El troceado es por caracteres con solape, cortando en el
último espacio disponible para no partir palabras.
"""

from __future__ import annotations

import io
import re

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown"}


class IngestError(ValueError):
    """Error de ingesta con mensaje apto para devolver al cliente."""


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Devuelve [(página, texto)]. Página es None en TXT/MD."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestError(
            f"Formato no soportado: '{ext or filename}'. Sube un PDF, TXT o MD."
        )
    if ext == ".pdf":
        return _extract_pdf(data)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return [(None, text)]


def _extract_pdf(data: bytes) -> list[tuple[int | None, str]]:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    except Exception as exc:  # pypdf lanza varias excepciones según el daño
        raise IngestError(f"No se pudo leer el PDF: {exc}") from exc
    if not any(text.strip() for _, text in pages):
        raise IngestError(
            "El PDF no contiene texto extraíble (¿es un escaneo? Haría falta OCR)."
        )
    return pages


def chunk_pages(
    pages: list[tuple[int | None, str]], chunk_size: int = 900, overlap: int = 150
) -> list[tuple[int | None, str]]:
    """Trocea cada página conservando metadatos de página."""
    chunks: list[tuple[int | None, str]] = []
    for page, text in pages:
        for piece in chunk_text(text, chunk_size, overlap):
            chunks.append((page, piece))
    return chunks


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size debe ser > overlap >= 0")
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            # Cortar en el último salto de párrafo/frase/espacio razonable.
            cut = max(
                normalized.rfind("\n\n", start, end),
                normalized.rfind(". ", start, end),
                normalized.rfind(" ", start, end),
            )
            if cut > start + chunk_size // 2:
                end = cut + 1
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks
