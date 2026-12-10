# Asistente de documentos con IA (RAG)

> **EN summary:** A document Q&A assistant built with FastAPI. Upload PDF/TXT/Markdown
> files and ask questions; answers are built only from your documents and always carry
> citations (file, page, chunk, score). It runs **for free with no API key** using a
> hand-written TF-IDF retriever and extractive answering, and can optionally switch to
> OpenAI-compatible embeddings + LLM via environment variables. Includes tests,
> an evaluation script, Docker and CI.

Proyecto de [Javier Escudero](https://github.com/Listo2002) ·
[Portfolio](https://cv-javier-escudero.vercel.app/) ·
[LinkedIn](https://www.linkedin.com/in/javier-e-g/)

## El problema

En cualquier empresa la información vive en PDFs: manuales, facturas, contratos,
FAQs. Buscar a mano es lento y un chatbot genérico inventa respuestas. Este proyecto
aplica el patrón **RAG** (Retrieval-Augmented Generation) con una regla estricta:
**solo se responde desde los documentos subidos, citando la fuente**, y si la
información no consta, se dice que no consta.

## Arquitectura

```mermaid
flowchart LR
    U[Usuario / navegador] -->|sube PDF·TXT·MD| API[FastAPI]
    API --> ING[ingest.py<br/>extracción + troceado<br/>con página y solape]
    ING --> DB[(SQLite<br/>documentos + fragmentos<br/>+ vectores opcionales)]
    U -->|pregunta| API
    API --> RET[retrieval.py<br/>TF-IDF propio o<br/>embeddings + coseno]
    DB --> RET
    RET --> ANS[answering.py<br/>extractiva sin LLM<br/>o LLM con contexto]
    ANS -->|respuesta + citas| U
```

Capas separadas y defendibles en entrevista:

| Módulo | Responsabilidad |
|---|---|
| `app/main.py` | API HTTP (FastAPI) y página estática |
| `app/service.py` | Orquesta ingesta y pregunta-respuesta |
| `app/ingest.py` | Extracción PDF/TXT/MD con páginas, troceado con solape |
| `app/retrieval.py` | TF-IDF + coseno implementado a mano; embeddings opcionales |
| `app/answering.py` | Respuesta extractiva citada o LLM restringido al contexto |
| `app/store.py` | Persistencia SQLite (documentos, fragmentos, vectores) |
| `app/config.py` | Configuración por variables de entorno |

## Características

- Subida de **PDF** (con número de página), **TXT** y **Markdown**, con límite de
  tamaño y errores claros (formato no soportado, PDF escaneado sin texto, etc.).
- Troceado con solape conservando metadatos de página para poder citarla.
- **Modo local gratuito (por defecto):** recuperación TF-IDF implementada desde cero
  (tokenización sin acentos, stopwords ES/EN, IDF, similitud coseno) y respuesta
  extractiva: las frases salen literales de tus documentos, con citas `[1]`, `[2]`…
- **Rechazo honesto:** si ningún fragmento supera el umbral de confianza, responde
  «No consta en los documentos…» en vez de inventar.
- **Modo API opcional:** con `OPENAI_API_KEY` + `EMBEDDING_MODEL` usa embeddings de
  cualquier API compatible con OpenAI; con `LLM_MODEL` genera la respuesta con un
  LLM instruido a usar solo el contexto y citar. Si la API falla, cae al modo local.
- Interfaz web en español (subida con arrastrar y soltar, lista de documentos,
  preguntas y tarjetas de citas) y API REST documentada en `/docs`.
- Evaluación reproducible (`scripts/evaluate.py`), tests, Docker y CI.

## Inicio rápido

### Local (Python 3.12)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Abre http://localhost:8000 y sube los documentos de `samples/` para probar.

### Docker

```bash
docker compose up --build
```

### Ejemplos con curl

```bash
# Subir un documento
curl -F "file=@samples/manual-empresa-ficticia.md" localhost:8000/documents

# Preguntar
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "¿Cuántos días de vacaciones hay al año?", "top_k": 3}'

# Listar / estadísticas / borrar
curl localhost:8000/documents
curl localhost:8000/stats
curl -X DELETE localhost:8000/documents/1
```

Respuesta de `/ask` (resumen): `answer`, `mode`
(`extractive` | `llm` | `refusal`), `retrieval` (`tfidf` | `embeddings`),
`confidence` y `citations[]` con documento, página, fragmento, extracto y score.

## Modos de recuperación y respuesta

| | Sin clave (defecto) | Con variables de entorno |
|---|---|---|
| Recuperación | TF-IDF léxico, explicable, coste 0 | Embeddings semánticos + coseno |
| Respuesta | Extractiva, frases literales citadas | LLM solo con el contexto recuperado |
| Activación | — | `OPENAI_API_KEY`, `EMBEDDING_MODEL`, `LLM_MODEL` (ver `.env.example`) |

TF-IDF es léxico: brilla con términos exactos (cifras, nombres, cláusulas) y falla
con sinónimos lejanos. Los embeddings cubren ese caso a cambio de coste y red.
Tener ambos y poder comparar es una decisión deliberada del diseño.

## Evaluación

`scripts/evaluate.py` ingiere `samples/` en una base temporal y responde las
9 preguntas de `eval/questions.json` (8 respondibles + 1 fuera de alcance),
midiendo si la fuente esperada se cita y si aparecen las palabras clave.

Resultados medidos en modo local (TF-IDF, sin clave):

```
Preguntas respondibles: 8
Hit rate (fuente esperada citada): 8/8 = 100%
Cobertura de keywords: 11/12 = 92%
Rechazo correcto fuera de alcance: 1/1
```

Son documentos de ejemplo pequeños y ficticios: las cifras validan el pipeline,
no pretenden ser un benchmark general.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q        # 17 tests, sin red ni clave
python scripts/evaluate.py
```

Cubren troceado, extracción TXT/PDF con páginas, ranking TF-IDF, flujo completo
subir → preguntar con citas → borrar, rechazo por baja confianza y validación
de subidas (formato, vacío, tamaño).

## Decisiones de diseño

- **Sin coste por defecto:** cualquiera puede clonar y ejecutar el proyecto sin
  claves ni tarjeta; la IA de pago es un extra, no un requisito.
- **Citas siempre:** cada respuesta enlaza documento, página y fragmento con su
  score, para que un humano pueda verificarla en segundos.
- **SQLite y búsqueda lineal:** suficiente y simple para miles de fragmentos en
  un MVP monousuario; la interfaz de `store.py` es el punto de sustitución.
- **Caída elegante:** si la API de embeddings/LLM falla, el sistema sigue
  respondiendo en modo local en vez de devolver un error.

## Limitaciones conocidas

- TF-IDF no entiende sinónimos; para eso está el modo embeddings.
- PDFs escaneados sin capa de texto necesitan OCR (no incluido).
- Sin autenticación ni multiusuario: pensado como MVP/demo local.
- La búsqueda lineal no escala a millones de fragmentos.

## Roadmap

- [ ] PostgreSQL + pgvector y búsqueda ANN
- [ ] OCR para PDFs escaneados
- [ ] Autenticación y documentos por usuario
- [ ] Re-ranking de fragmentos y respuestas en streaming
- [ ] Más preguntas de evaluación y comparación TF-IDF vs embeddings

## Estructura

```
app/            API, servicio RAG, ingesta, recuperación, respuesta, persistencia
app/static/     interfaz web (HTML/CSS/JS sin build)
samples/        documentos ficticios de ejemplo
eval/           preguntas de evaluación con fuente y keywords esperadas
scripts/        evaluate.py
tests/          suite pytest
Dockerfile · docker-compose.yml · .github/workflows/ci.yml
```
