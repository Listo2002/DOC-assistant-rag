"""Configuración leída de variables de entorno.

Sin ninguna variable, la aplicación funciona en modo local y gratuito:
recuperación TF-IDF y respuesta extractiva. Las variables OPENAI_* /
EMBEDDING_MODEL / LLM_MODEL activan, de forma opcional, una API
compatible con OpenAI para embeddings y/o generación.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    db_path: Path = BASE_DIR / "data" / "doc_assistant.db"
    max_upload_mb: float = 10.0
    chunk_size: int = 900          # caracteres por fragmento
    chunk_overlap: int = 150       # solape entre fragmentos consecutivos
    min_score_tfidf: float = 0.08  # por debajo, se responde "no consta"
    min_score_embedding: float = 0.25
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = ""
    llm_model: str = ""

    @property
    def embeddings_enabled(self) -> bool:
        return bool(self.openai_api_key and self.embedding_model)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.openai_api_key and self.llm_model)

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_path=Path(os.getenv("DB_PATH", str(BASE_DIR / "data" / "doc_assistant.db"))),
            max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "10")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
            min_score_tfidf=float(os.getenv("MIN_SCORE_TFIDF", "0.08")),
            min_score_embedding=float(os.getenv("MIN_SCORE_EMBEDDING", "0.25")),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            embedding_model=os.getenv("EMBEDDING_MODEL", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
        )
