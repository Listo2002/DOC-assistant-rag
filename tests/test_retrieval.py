from app.retrieval import TfidfIndex, cosine, tokenize
from app.store import Chunk


def chunk(id_: int, text: str) -> Chunk:
    return Chunk(id=id_, document_id=1, document_name="doc.md", chunk_index=id_, page=None, text=text)


def test_tokenize_removes_accents_and_stopwords():
    assert tokenize("¿Cuántos días de vacaciones hay?") == ["dias", "vacaciones"]


def test_tfidf_ranks_relevant_chunk_first():
    chunks = [
        chunk(1, "La garantía de la mochila es de tres años y cubre cremalleras."),
        chunk(2, "Las vacaciones son 23 días laborables al año, solicitadas con antelación."),
        chunk(3, "La factura vence a los 30 días con un recargo mensual del 1 por ciento."),
    ]
    results = TfidfIndex(chunks).search("¿cuántos días de vacaciones hay?", top_k=2)
    assert results[0].chunk.id == 2
    assert results[0].score > 0


def test_tfidf_no_match_returns_empty():
    index = TfidfIndex([chunk(1, "Texto sobre mochilas y garantía.")])
    assert index.search("capital de Australia") == []


def test_cosine():
    assert cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
