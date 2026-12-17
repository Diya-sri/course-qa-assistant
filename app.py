"""Flask web app: ask questions, see cited answers, open the cited PDF page,
and upload your own lecture PDFs.

    python app.py                      # http://localhost:5000

Settings come from environment variables:
    COURSEQA_PDF_DIR     folder of PDFs to index (default data/sample_lectures)
    COURSEQA_UPLOAD_DIR  where uploaded PDFs are saved (default data/uploads, git-ignored)
    COURSEQA_EMBEDDER    minilm (default) or lsa (offline, no model download)
    COURSEQA_GENERATOR   extractive (default), hf or ollama
    COURSEQA_MODEL       model name for the hf or ollama generator (optional)
    COURSEQA_RETRIEVER   hybrid (default), bm25 or dense
    COURSEQA_ALLOW_UPLOAD  1 (default) or 0; set 0 on a public demo so strangers can't upload files

In production run it with gunicorn:  gunicorn "app:create_app()"
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from courseqa import CourseQA, build_index

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent


def _default_embedder() -> str:
    wanted = os.environ.get("COURSEQA_EMBEDDER", "minilm")
    if wanted != "lsa":
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            log.warning("sentence-transformers not installed; falling back to the offline 'lsa' embedder")
            return "lsa"
    return wanted


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.update(
        PDF_DIR=os.environ.get("COURSEQA_PDF_DIR", str(ROOT / "data" / "sample_lectures")),
        UPLOAD_DIR=os.environ.get("COURSEQA_UPLOAD_DIR", str(ROOT / "data" / "uploads")),
        EMBEDDER=None,
        GENERATOR=os.environ.get("COURSEQA_GENERATOR", "extractive"),
        MODEL=os.environ.get("COURSEQA_MODEL") or None,
        RETRIEVER=os.environ.get("COURSEQA_RETRIEVER", "hybrid"),
        ALLOW_UPLOAD=os.environ.get("COURSEQA_ALLOW_UPLOAD", "1") not in ("0", "false", "False"),
        MAX_CONTENT_LENGTH=50 * 1024 * 1024,  # 50 MB per upload request
    )
    if config:
        app.config.update(config)
    if not app.config["EMBEDDER"]:
        app.config["EMBEDDER"] = _default_embedder()

    state: dict = {}
    lock = threading.Lock()

    def rebuild() -> None:
        index = build_index([app.config["PDF_DIR"], app.config["UPLOAD_DIR"]], embedder=app.config["EMBEDDER"])
        state["qa"] = CourseQA(index, generator=app.config["GENERATOR"], retriever=app.config["RETRIEVER"],
                               model=app.config["MODEL"])

    rebuild()

    @app.get("/")
    def home():
        return render_template("index.html", allow_upload=app.config["ALLOW_UPLOAD"])

    @app.get("/api/documents")
    def documents():
        pages: dict[str, set[int]] = {}
        for c in state["qa"].index.chunks:
            pages.setdefault(c.source, set()).add(c.page)
        return jsonify([{"source": s, "pages": len(p)} for s, p in sorted(pages.items())])

    @app.post("/api/ask")
    def ask():
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Please type a question."}), 400
        if len(question) > 1000:
            return jsonify({"error": "Question is too long (1000 characters max)."}), 400
        with lock:
            answer = state["qa"].ask(question)
        return jsonify(answer.to_dict())

    @app.post("/api/upload")
    def upload():
        if not app.config["ALLOW_UPLOAD"]:
            return jsonify({"error": "Uploads are turned off on this demo."}), 403
        files = request.files.getlist("files")
        upload_dir = Path(app.config["UPLOAD_DIR"])
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for f in files:
            name = secure_filename(f.filename or "")
            if not name.lower().endswith(".pdf"):
                continue
            head = f.stream.read(5)
            f.stream.seek(0)
            if head != b"%PDF-":
                continue
            f.save(upload_dir / name)
            saved.append(name)
        if not saved:
            return jsonify({"error": "No PDF files received."}), 400
        with lock:
            rebuild()
        return jsonify({"saved": saved, "chunks": len(state["qa"].index.chunks)})

    @app.get("/pdf/<path:name>")
    def pdf(name: str):
        safe = secure_filename(name)
        if safe != name or not safe.lower().endswith(".pdf"):
            abort(404)
        for folder in (app.config["UPLOAD_DIR"], app.config["PDF_DIR"]):
            if (Path(folder) / safe).is_file():
                return send_from_directory(folder, safe)
        abort(404)

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
