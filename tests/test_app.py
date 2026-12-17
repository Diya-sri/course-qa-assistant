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
