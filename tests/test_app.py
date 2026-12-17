import io

import pytest

from app import create_app


@pytest.fixture()
def client(sample_dir, tmp_path):
    app = create_app({"PDF_DIR": str(sample_dir), "UPLOAD_DIR": str(tmp_path / "uploads"),
                      "EMBEDDER": "lsa", "GENERATOR": "extractive"})
    app.testing = True
    return app.test_client()


def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Course Q&amp;A Assistant" in r.data


def test_documents_lists_the_sample_lectures(client):
    docs = client.get("/api/documents").get_json()
    assert len(docs) == 4 and sum(d["pages"] for d in docs) == 34


def test_ask_returns_answer_with_citations(client):
    r = client.post("/api/ask", json={"question": "What does stratified k-fold cross-validation do?"})
    data = r.get_json()
    assert r.status_code == 200
    assert data["citations"][0]["source"] == "lecture04_model_evaluation.pdf"
    assert data["citations"][0]["page"] == 4
    assert len(data["sources"]) == 5


def test_ask_rejects_empty_question(client):
    assert client.post("/api/ask", json={"question": "  "}).status_code == 400


def test_pdf_route_serves_files_and_blocks_path_tricks(client):
    assert client.get("/pdf/lecture01_linear_models.pdf").status_code == 200
    assert client.get("/pdf/../app.py").status_code == 404


def test_upload_adds_a_pdf_and_reindexes(client, sample_dir):
    pdf_bytes = (sample_dir / "lecture04_model_evaluation.pdf").read_bytes()
    r = client.post("/api/upload", data={"files": (io.BytesIO(pdf_bytes), "my_notes.pdf")},
                    content_type="multipart/form-data")
    assert r.status_code == 200 and r.get_json()["saved"] == ["my_notes.pdf"]
    docs = {d["source"] for d in client.get("/api/documents").get_json()}
    assert "my_notes.pdf" in docs


def test_upload_rejects_non_pdf(client):
    r = client.post("/api/upload", data={"files": (io.BytesIO(b"hello"), "notes.pdf")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_uploads_can_be_turned_off_for_a_public_demo(sample_dir, tmp_path):
    app = create_app({"PDF_DIR": str(sample_dir), "UPLOAD_DIR": str(tmp_path), "EMBEDDER": "lsa",
                      "ALLOW_UPLOAD": False})
    c = app.test_client()
    assert b"upload-form" not in c.get("/").data.split(b"<script>")[0]
    r = c.post("/api/upload", data={"files": (io.BytesIO(b"%PDF-1.4"), "x.pdf")}, content_type="multipart/form-data")
    assert r.status_code == 403


# ---- public demo mode: each visitor gets private uploads next to the sample lectures ----

@pytest.fixture()
def demo_app(sample_dir, tmp_path):
    app = create_app({"PDF_DIR": str(sample_dir), "UPLOAD_DIR": str(tmp_path / "uploads"), "EMBEDDER": "lsa",
                      "UPLOAD_SCOPE": "visitor", "MAX_VISITOR_FILES": 2, "MAX_PDF_PAGES": 20,
                      "SECRET_KEY": "test"})
    app.testing = True
    return app


def _upload(client, pdf_bytes, name):
    return client.post("/api/upload", data={"files": (io.BytesIO(pdf_bytes), name)},
                       content_type="multipart/form-data")


def test_visitor_uploads_are_private(demo_app, sample_dir):
    alice, bob = demo_app.test_client(), demo_app.test_client()
    pdf_bytes = (sample_dir / "lecture04_model_evaluation.pdf").read_bytes()
    r = _upload(alice, pdf_bytes, "alice_notes.pdf")
    assert r.status_code == 200 and r.get_json()["saved"] == ["alice_notes.pdf"]
    alice_docs = {d["source"]: d for d in alice.get("/api/documents").get_json()}
    assert alice_docs["alice_notes.pdf"]["uploaded"] and len(alice_docs) == 5
    assert alice.get("/pdf/alice_notes.pdf").status_code == 200
    # Bob still sees only the four sample lectures and cannot open Alice's file.
    bob_docs = {d["source"] for d in bob.get("/api/documents").get_json()}
    assert bob_docs == {p.name for p in sample_dir.glob("*.pdf")}
    assert bob.get("/pdf/alice_notes.pdf").status_code == 404
    assert bob.get("/pdf/lecture01_linear_models.pdf").status_code == 200


def test_visitor_upload_is_searchable_and_can_be_removed(demo_app, sample_dir):
    c = demo_app.test_client()
    _upload(c, (sample_dir / "lecture04_model_evaluation.pdf").read_bytes(), "notes.pdf")
    data = c.post("/api/ask", json={"question": "What does stratified k-fold cross-validation do?"}).get_json()
    assert {s["source"] for s in data["sources"]} & {"notes.pdf", "lecture04_model_evaluation.pdf"}
    assert c.post("/api/uploads/clear").status_code == 200
    assert "notes.pdf" not in {d["source"] for d in c.get("/api/documents").get_json()}


def test_visitor_limits(demo_app, sample_dir):
    c = demo_app.test_client()
    small = (sample_dir / "lecture04_model_evaluation.pdf").read_bytes()  # 8 pages
    assert _upload(c, small, "a.pdf").status_code == 200
    assert _upload(c, small, "b.pdf").status_code == 200
    r = _upload(c, small, "c.pdf")  # third file is over the limit of 2
    assert r.status_code == 400 and "limit" in r.get_json()["error"]
    assert _upload(c, small, "a.pdf").status_code == 200  # replacing your own file is fine


def test_visitor_rejects_long_and_fake_pdfs(demo_app, sample_dir, tmp_path):
    from pypdf import PdfReader, PdfWriter
    writer = PdfWriter()
    for f in sorted(sample_dir.glob("*.pdf")):  # 34 pages, over the limit of 20
        for page in PdfReader(str(f)).pages:
            writer.add_page(page)
    buf = io.BytesIO()
    writer.write(buf)
    c = demo_app.test_client()
    r = _upload(c, buf.getvalue(), "big.pdf")
    assert r.status_code == 400 and "pages" in r.get_json()["error"]
    assert _upload(c, b"%PDF-1.4 not really a pdf", "fake.pdf").status_code == 400
    assert _upload(c, b"hello", "notes.txt").status_code == 400


def test_upload_size_limit(sample_dir, tmp_path):
    app = create_app({"PDF_DIR": str(sample_dir), "UPLOAD_DIR": str(tmp_path), "EMBEDDER": "lsa",
                      "UPLOAD_SCOPE": "visitor", "MAX_UPLOAD_MB": 0.002, "SECRET_KEY": "test"})
    c = app.test_client()
    r = _upload(c, (sample_dir / "lecture04_model_evaluation.pdf").read_bytes(), "x.pdf")
    assert r.status_code == 413 and "MB" in r.get_json()["error"]
