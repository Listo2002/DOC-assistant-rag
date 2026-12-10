"""Evaluación del sistema RAG con las preguntas de eval/questions.json.

Ingiere los documentos de samples/ en una base de datos temporal y mide:
- Hit rate: la fuente esperada aparece entre las citas devueltas.
- Cobertura de palabras clave: las keywords esperadas aparecen en la
  respuesta o en los fragmentos citados.
- Rechazo correcto: las preguntas fuera de alcance reciben "no consta".

Uso:  python scripts/evaluate.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.service import ask_question, ingest_document
from app.store import Store

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(db_path=Path(tmp) / "eval.db")
        store = Store(settings.db_path)
        for sample in sorted((ROOT / "samples").iterdir()):
            if sample.suffix.lower() in {".md", ".txt", ".pdf"}:
                ingest_document(store, settings, sample.name, sample.read_bytes())

        answerable = [q for q in questions if q["expected_source"]]
        unanswerable = [q for q in questions if not q["expected_source"]]
        hits = 0
        keyword_total = 0
        keyword_found = 0
        refusals_ok = 0

        for item in questions:
            result = ask_question(store, settings, item["question"], top_k=4)
            cited_sources = [c.document_name for c in result.citations]
            haystack = (result.answer + " " + " ".join(c.snippet for c in result.citations)).lower()

            if item["expected_source"]:
                hit = item["expected_source"] in cited_sources
                hits += hit
                found = [k for k in item["expected_keywords"] if k.lower() in haystack]
                keyword_total += len(item["expected_keywords"])
                keyword_found += len(found)
                status = "OK " if hit else "MISS"
                print(f"[{status}] {item['question']}")
                print(f"       fuente esperada: {item['expected_source']} | citadas: {cited_sources}")
                print(f"       keywords: {len(found)}/{len(item['expected_keywords'])} {found} | confianza {result.confidence:.2f}")
            else:
                ok = result.mode == "refusal"
                refusals_ok += ok
                print(f"[{'OK ' if ok else 'MISS'}] (fuera de alcance) {item['question']}")
                print(f"       modo: {result.mode} | confianza {result.confidence:.2f}")

        print("\n--- Resumen ---")
        print(f"Preguntas respondibles: {len(answerable)}")
        print(f"Hit rate (fuente esperada citada): {hits}/{len(answerable)} = {hits / max(len(answerable), 1):.0%}")
        print(f"Cobertura de keywords: {keyword_found}/{keyword_total} = {keyword_found / max(keyword_total, 1):.0%}")
        if unanswerable:
            print(f"Rechazo correcto fuera de alcance: {refusals_ok}/{len(unanswerable)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
