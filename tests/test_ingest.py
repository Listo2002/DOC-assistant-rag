import pytest

from app.ingest import IngestError, chunk_pages, chunk_text, extract_pages


def make_pdf(text: str) -> bytes:
    """PDF mínimo de una página con texto, generado sin dependencias."""
    stream = f"BT /F1 12 Tf 50 750 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref}\n%%EOF"
    ).encode()
    return bytes(out)


def test_extract_txt():
    pages = extract_pages("nota.txt", "Hola mundo".encode())
    assert pages == [(None, "Hola mundo")]


def test_extract_pdf_keeps_page_numbers():
    pages = extract_pages("doc.pdf", make_pdf("Las vacaciones son 23 dias al ano"))
    assert pages[0][0] == 1
    assert "vacaciones" in pages[0][1]


def test_unsupported_extension():
    with pytest.raises(IngestError):
        extract_pages("foto.png", b"\x89PNG")


def test_chunking_overlap_and_size():
    text = " ".join(f"palabra{i}" for i in range(400))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    # El solape hace que el inicio de un chunk aparezca en el anterior.
    assert chunks[1].split()[0] in chunks[0]


def test_chunk_pages_preserves_page():
    chunks = chunk_pages([(1, "Texto de la primera página."), (2, "Texto de la segunda.")])
    assert [page for page, _ in chunks] == [1, 2]


def test_empty_text_chunks_to_nothing():
    assert chunk_text("   \n\n  ") == []
