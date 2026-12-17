"""Flask web app: ask questions, see cited answers, open the cited PDF page,
and upload your own lecture PDFs.

    python app.py                      # http://localhost:5000

Settings come from environment variables:
    COURSEQA_PDF_DIR       folder of PDFs to index (default data/sample_lectures)
    COURSEQA_UPLOAD_DIR    where uploaded PDFs are saved (default data/uploads, git-ignored)
    COURSEQA_EMBEDDER      minilm (default) or lsa (offline, no model download)
    COURSEQA_GENERATOR     extractive (default), hf or ollama
    COURSEQA_MODEL         model name for the hf or ollama generator (optional)
    COURSEQA_RETRIEVER     hybrid (default), bm25 or dense
    COURSEQA_ALLOW_UPLOAD  1 (default) or 0 to hide the upload form
    COURSEQA_UPLOAD_SCOPE  shared (default): uploads join one index for everyone, fine on your own machine.
                           visitor: each browser gets its own private uploads next to the sample
                           lectures, so strangers on a public demo never see each other's files.
    COURSEQA_MAX_UPLOAD_MB      size limit per upload request (default 10)
    COURSEQA_MAX_PDF_PAGES      page limit per PDF (default 100)
    COURSEQA_MAX_VISITOR_FILES  PDFs one visitor can keep at a time (default 3)
    COURSEQA_VISITOR_TTL_HOURS  visitor uploads are deleted after this many hours (default 2)

In production run it with gunicorn:  gunicorn "app:create_app()"
"""
from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory, session
from pypdf import PdfReader
from werkzeug.utils import secure_filename

from courseqa import CourseQA, build_index

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
VISITOR_ID = re.compile(r"^[0-9a-f]{32}$")
MAX_CACHED_VISITORS = 5          # per-visitor indexes kept in memory (the rest are rebuilt on demand)
MAX_TOTAL_UPLOAD_MB = 200        # stop accepting uploads if the upload folder grows past this


def _env_flag(name: str, default: str) -> bool:
    return os.environ.get(name, default) not in ("0", "false", "False", "no")


def _default_embedder() -> str:
    wanted = os.environ.get("COURSEQA_EMBEDDER", "minilm")
    if wanted != "lsa":
        try:
            import sentence_transformers  # noqa: F401
        except ImportError:
            log.warning("sentence-transformers not installed; falling back to the offline 'lsa' embedder")
            return "lsa"
    return wanted


def _folder_mb(folder: Path) -> float:
    if not folder.is_dir():
        return 0.0
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / (1024 * 1024)


def create_app(config: dict | None = None) -> Flask:
    app = Flask(__name__)
    max_mb = float(os.environ.get("COURSEQA_MAX_UPLOAD_MB", "10"))
    app.config.update(
        PDF_DIR=os.environ.get("COURSEQA_PDF_DIR", str(ROOT / "data" / "sample_lectures")),
        UPLOAD_DIR=os.environ.get("COURSEQA_UPLOAD_DIR", str(ROOT / "data" / "uploads")),
        EMBEDDER=None,
        GENERATOR=os.environ.get("COURSEQA_GENERATOR", "extractive"),
        MODEL=os.environ.get("COURSEQA_MODEL") or None,
        RETRIEVER=os.environ.get("COURSEQA_RETRIEVER", "hybrid"),
        ALLOW_UPLOAD=_env_flag("COURSEQA_ALLOW_UPLOAD", "1"),
        UPLOAD_SCOPE=os.environ.get("COURSEQA_UPLOAD_SCOPE", "shared"),
        MAX_UPLOAD_MB=max_mb,
        MAX_PDF_PAGES=int(os.environ.get("COURSEQA_MAX_PDF_PAGES", "100")),
        MAX_VISITOR_FILES=int(os.environ.get("COURSEQA_MAX_VISITOR_FILES", "3")),
        VISITOR_TTL_HOURS=float(os.environ.get("COURSEQA_VISITOR_TTL_HOURS", "2")),
        SECRET_KEY=os.environ.get("COURSEQA_SECRET_KEY") or secrets.token_hex(32),
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if config:
        app.config.update(config)
    if "MAX_CONTENT_LENGTH" not in (config or {}):
        app.config["MAX_CONTENT_LENGTH"] = int(app.config["MAX_UPLOAD_MB"] * 1024 * 1024)
    if not app.config["EMBEDDER"]:
        app.config["EMBEDDER"] = _default_embedder()
    if app.config["UPLOAD_SCOPE"] not in ("shared", "visitor"):
        raise ValueError("COURSEQA_UPLOAD_SCOPE must be 'shared' or 'visitor'")
    per_visitor = app.config["UPLOAD_SCOPE"] == "visitor"

    pdf_dir = Path(app.config["PDF_DIR"])
    upload_root = Path(app.config["UPLOAD_DIR"])
    lock = threading.Lock()

    def make_qa(folders: list) -> CourseQA:
        index = build_index(folders, embedder=app.config["EMBEDDER"])
        return CourseQA(index, generator=app.config["GENERATOR"], retriever=app.config["RETRIEVER"],
                        model=app.config["MODEL"])

    # The sample lectures are always indexed. In shared mode uploads join this one index;
    # in visitor mode it is the index every visitor starts from.
    state: dict = {"base": make_qa([pdf_dir] if per_visitor else [pdf_dir, upload_root])}
    visitors: OrderedDict[str, CourseQA] = OrderedDict()

    # ---- whose files and index does this request use? ----
    def visitor_id(create: bool = False) -> str | None:
        vid = session.get("vid")
        if vid and VISITOR_ID.match(vid):
            return vid
        if create:
            vid = secrets.token_hex(16)
            session["vid"] = vid
            session.permanent = False
            return vid
        return None

    def visitor_dir(vid: str) -> Path:
        return upload_root / vid

    def visitor_pdfs(vid: str | None) -> list[Path]:
        if not vid or not visitor_dir(vid).is_dir():
            return []
        return sorted(visitor_dir(vid).glob("*.pdf"))

    def current_qa() -> CourseQA:
        if not per_visitor:
            return state["base"]
        vid = visitor_id()
        if not visitor_pdfs(vid):
            return state["base"]
        if vid in visitors:
            visitors.move_to_end(vid)
            return visitors[vid]
        qa = make_qa([pdf_dir, visitor_dir(vid)])
        visitors[vid] = qa
        while len(visitors) > MAX_CACHED_VISITORS:
            visitors.popitem(last=False)
        return qa

    def drop_visitor(vid: str) -> None:
        visitors.pop(vid, None)
        shutil.rmtree(visitor_dir(vid), ignore_errors=True)

    def clean_old_visitors() -> None:
        if not per_visitor or not upload_root.is_dir():
            return
        cutoff = time.time() - app.config["VISITOR_TTL_HOURS"] * 3600
        for d in upload_root.iterdir():
            if d.is_dir() and VISITOR_ID.match(d.name) and d.stat().st_mtime < cutoff:
                drop_visitor(d.name)

    # ---- routes ----
    @app.get("/")
    def home():
        return render_template("index.html", allow_upload=app.config["ALLOW_UPLOAD"], per_visitor=per_visitor,
                               max_mb=int(app.config["MAX_UPLOAD_MB"]), max_pages=app.config["MAX_PDF_PAGES"],
                               max_files=app.config["MAX_VISITOR_FILES"],
                               ttl_hours=app.config["VISITOR_TTL_HOURS"])

    @app.get("/api/documents")
    def documents():
        with lock:
            qa = current_qa()
        pages: dict[str, set[int]] = {}
        for c in qa.index.chunks:
            pages.setdefault(c.source, set()).add(c.page)
        mine = {p.name for p in visitor_pdfs(visitor_id())} if per_visitor else set()
        return jsonify([{"source": s, "pages": len(p), "uploaded": s in mine} for s, p in sorted(pages.items())])

    @app.post("/api/ask")
    def ask():
        data = request.get_json(silent=True) or {}
        question = (data.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Please type a question."}), 400
        if len(question) > 1000:
            return jsonify({"error": "Question is too long (1000 characters max)."}), 400
        with lock:
            answer = current_qa().ask(question)
        return jsonify(answer.to_dict())

    @app.post("/api/upload")
    def upload():
        if not app.config["ALLOW_UPLOAD"]:
            return jsonify({"error": "Uploads are turned off on this demo."}), 403
        files = [f for f in request.files.getlist("files") if f and f.filename]
        if not files:
            return jsonify({"error": "Choose at least one PDF."}), 400
        with lock:
            clean_old_visitors()
            if per_visitor and _folder_mb(upload_root) > MAX_TOTAL_UPLOAD_MB:
                return jsonify({"error": "The demo is busy right now. Please try again later."}), 503
            if per_visitor:
                vid = visitor_id(create=True)
                target = visitor_dir(vid)
                room = app.config["MAX_VISITOR_FILES"] - len(visitor_pdfs(vid))
            else:
                vid, target, room = None, upload_root, len(files)
            target.mkdir(parents=True, exist_ok=True)

            saved, skipped = [], []
            for f in files:
                name = secure_filename(f.filename or "")
                if not name.lower().endswith(".pdf"):
                    skipped.append({"name": f.filename, "reason": "not a PDF"})
                    continue
                if f.stream.read(5) != b"%PDF-":
                    skipped.append({"name": f.filename, "reason": "not a valid PDF file"})
                    continue
                f.stream.seek(0)
                if per_visitor and (pdf_dir / name).exists():
                    name = "my_" + name  # keep uploads from shadowing a sample lecture
                replacing = (target / name).exists()
                if per_visitor and not replacing and room <= 0:
                    skipped.append({"name": f.filename,
                                    "reason": f"limit of {app.config['MAX_VISITOR_FILES']} PDFs reached"})
                    continue
                path = target / name
                f.save(path)
                problem = None
                try:
                    reader = PdfReader(str(path))
                    if reader.is_encrypted:
                        problem = "password-protected PDFs are not supported"
                    elif len(reader.pages) > app.config["MAX_PDF_PAGES"]:
                        problem = f"more than {app.config['MAX_PDF_PAGES']} pages"
                    elif not any((p.extract_text() or "").strip() for p in reader.pages):
                        problem = "no text found (scanned PDFs are not supported)"
                except Exception:  # noqa: BLE001 - any parse failure means we can't index it
                    problem = "could not read this PDF"
                if problem:
                    path.unlink(missing_ok=True)
                    skipped.append({"name": f.filename, "reason": problem})
                    continue
                saved.append(name)
                if not replacing:
                    room -= 1

            if not saved:
                if per_visitor and not visitor_pdfs(vid):
                    shutil.rmtree(target, ignore_errors=True)
                reasons = "; ".join(f"{s['name']}: {s['reason']}" for s in skipped)
                return jsonify({"error": f"No PDFs were added. {reasons}", "skipped": skipped}), 400

            if per_visitor:
                visitors.pop(vid, None)
                qa = current_qa()
            else:
                state["base"] = make_qa([pdf_dir, upload_root])
                qa = state["base"]
        return jsonify({"saved": saved, "skipped": skipped, "chunks": len(qa.index.chunks)})

    @app.post("/api/uploads/clear")
    def clear_uploads():
        if not per_visitor:
            return jsonify({"error": "Only available when each visitor has their own uploads."}), 400
        vid = visitor_id()
        if vid:
            with lock:
                drop_visitor(vid)
        return jsonify({"cleared": True})

    @app.get("/pdf/<path:name>")
    def pdf(name: str):
        safe = secure_filename(name)
        if safe != name or not safe.lower().endswith(".pdf"):
            abort(404)
        if per_visitor:
            vid = visitor_id()
            folders = ([visitor_dir(vid)] if vid else []) + [pdf_dir]
        else:
            folders = [upload_root, pdf_dir]
        for folder in folders:
            if (Path(folder) / safe).is_file():
                return send_from_directory(folder, safe)
        abort(404)

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": f"That upload is too big. The limit is {int(app.config['MAX_UPLOAD_MB'])} MB."}), 413

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
