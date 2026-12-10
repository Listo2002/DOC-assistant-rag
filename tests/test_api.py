from pathlib import Path

from tests.test_ingest import make_pdf

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def upload(client, name: str, data: bytes, content_type="text/plain"):
    return client.post("/documents", files={"file": (name, data, content_type)})


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["retrieval_default"] == "tfidf"
    assert body["llm_enabled"] is False


def test_upload_list_ask_delete_flow(client):
    data = (SAMPLES / "manual-empresa-ficticia.md").read_bytes()
    created = upload(client, "manual-empresa-ficticia.md", data, "text/markdown")
    assert created.status_code == 201
    doc = created.json()
    assert doc["chunks"] >= 1
    assert doc["embeddings"] == "disabled"

    docs = client.get("/documents").json()
    assert [d["name"] for d in docs] == ["manual-empresa-ficticia.md"]

    answer = client.post(
        "/ask", json={"question": "¿Cuántos días de vacaciones hay al año?"}
    ).json()
    assert answer["mode"] == "extractive"
    assert answer["retrieval"] == "tfidf"
    assert "23 días" in answer["answer"]
    assert answer["citations"]
    assert answer["citations"][0]["document_name"] == "manual-empresa-ficticia.md"
    assert answer["citations"][0]["score"] > 0

    assert client.delete(f"/documents/{doc['id']}").status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{doc['id']}").status_code == 404


def test_upload_pdf_and_cite_page(client):
    pdf = make_pdf("La garantia del producto es de tres anos completos")
    created = upload(client, "garantia.pdf", pdf, "application/pdf")
    assert created.status_code == 201
    assert created.json()["pages"] == 1

    answer = client.post("/ask", json={"question": "¿Cuánto dura la garantía?"}).json()
    assert answer["citations"][0]["page"] == 1


def test_low_confidence_refusal(client):
    upload(client, "faq.md", (SAMPLES / "faq-producto.md").read_bytes(), "text/markdown")
    answer = client.post("/ask", json={"question": "¿Cuál es la capital de Australia?"}).json()
    assert answer["mode"] == "refusal"
    assert "No consta" in answer["answer"]
    assert answer["citations"] == []


def test_ask_without_documents_refuses(client):
    answer = client.post("/ask", json={"question": "¿Cuántos días de vacaciones hay?"}).json()
    assert answer["mode"] == "refusal"
    assert answer["retrieval"] == "none"


def test_upload_validation(client):
    assert upload(client, "foto.png", b"\x89PNG", "image/png").status_code == 422
    assert upload(client, "vacio.txt", b"").status_code == 400
    too_big = b"x" * (2 * 1024 * 1024)  # límite del fixture: 1 MB
    assert upload(client, "grande.txt", too_big).status_code == 413


def test_stats(client):
    upload(client, "factura.txt", (SAMPLES / "factura-ejemplo.txt").read_bytes())
    stats = client.get("/stats").json()
    assert stats["documents"] == 1
    assert stats["chunks"] >= 1
    assert stats["embedded_chunks"] == 0
