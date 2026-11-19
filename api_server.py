"""
Findora AI — REST API Service (FastAPI)
=========================================
Exposes the face matching pipeline to the Node.js backend.

Endpoints:
    GET   /api/health           — Service health + DB stats.
    POST  /api/search           — 1:N identity search.
    POST  /api/verify           — 1:1 pair verification.

Expected integration::

    Node.js Backend ──HTTP──▶ Python AI Service ──▶ Face Matcher ──▶ DB

Usage:
    uvicorn api_server:app --host 0.0.0.0 --port 5000

    Or directly:
    python api_server.py
"""

import io
import os
import sys
import logging
import tempfile
import shutil
from pathlib import Path
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("findora.api")

# ---------------------------------------------------------------------------
# Check if FastAPI is available; fall back to Flask if not.
# ---------------------------------------------------------------------------
try:
    from fastapi import FastAPI, UploadFile, File, Form, HTTPException
    from fastapi.responses import JSONResponse
    import uvicorn
    USE_FASTAPI = True
except ImportError:
    USE_FASTAPI = False

if not USE_FASTAPI:
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        logger.error("Neither FastAPI nor Flask is installed.")
        sys.exit(1)

from face_matcher import FindoraFaceMatcher
from config import API_HOST, API_PORT, EMBEDDINGS_DB_FILE

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------
matcher: Optional[FindoraFaceMatcher] = None

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB


def _init_matcher():
    global matcher
    if matcher is None:
        logger.info("Loading face matcher …")
        matcher = FindoraFaceMatcher()
        logger.info("Face matcher ready (%d embeddings).", len(matcher.entries))


def _validate_image(data: bytes, filename: str) -> str:
    """Save uploaded bytes to a temp file after basic validation.
    Returns the temp file path."""
    ext = Path(filename).suffix.lower() if filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    if len(data) > MAX_FILE_SIZE:
        raise ValueError(f"File too large ({len(data)/(1024*1024):.1f} MB). Max: 20 MB.")
    if len(data) < 100:
        raise ValueError("File too small — likely not a valid image.")

    # Quick sanity check with PIL
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
    except Exception as exc:
        raise ValueError(f"Invalid or corrupt image: {exc}")

    # Write to temp
    tmp = tempfile.NamedTemporaryFile(suffix=ext or ".jpg", delete=False)
    tmp.write(data)
    tmp.close()
    return tmp.name


# ===========================================================================
# FastAPI Implementation
# ===========================================================================

if USE_FASTAPI:

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        _init_matcher()
        yield

    app = FastAPI(
        title="Findora AI — Face Recognition Service",
        version="2.0.0",
        lifespan=lifespan,
    )

    @app.get("/api/health")
    async def health():
        if matcher is None:
            return JSONResponse({"status": "not_ready"}, status_code=503)
        info = matcher.info()
        info["status"] = "ok"
        return info

    @app.post("/api/search")
    @app.post("/api/match")
    async def search(
        image: UploadFile = File(...),
        top_k: int = Form(10),
        threshold: Optional[float] = Form(None),
    ):
        if matcher is None:
            raise HTTPException(503, "Service not ready")

        data = await image.read()
        try:
            tmp_path = _validate_image(data, image.filename)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

        try:
            result = matcher.search(tmp_path, top_k=top_k, threshold=threshold)
            if "error" in result:
                return JSONResponse(result, status_code=422)
            return result
        except Exception as exc:
            logger.exception("Search error")
            raise HTTPException(500, f"Internal error: {exc}")
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @app.post("/api/verify")
    async def verify(
        image1: UploadFile = File(...),
        image2: UploadFile = File(...),
        threshold: Optional[float] = Form(None),
    ):
        if matcher is None:
            raise HTTPException(503, "Service not ready")

        data1 = await image1.read()
        data2 = await image2.read()
        try:
            tmp1 = _validate_image(data1, image1.filename)
            tmp2 = _validate_image(data2, image2.filename)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

        try:
            result = matcher.verify(tmp1, tmp2, threshold=threshold)
            if "error" in result:
                return JSONResponse(result, status_code=422)
            return result
        except Exception as exc:
            logger.exception("Verify error")
            raise HTTPException(500, f"Internal error: {exc}")
        finally:
            for p in [tmp1, tmp2]:
                if os.path.exists(p):
                    os.unlink(p)


# ===========================================================================
# Flask Fallback Implementation
# ===========================================================================

else:

    app = Flask(__name__)

    @app.before_request
    def ensure_matcher():
        _init_matcher()

    @app.route("/api/health", methods=["GET"])
    def health():
        if matcher is None:
            return jsonify({"status": "not_ready"}), 503
        info = matcher.info()
        info["status"] = "ok"
        return jsonify(info)

    @app.route("/api/search", methods=["POST"])
    @app.route("/api/match", methods=["POST"])
    def search():
        if matcher is None:
            return jsonify({"error": "Service not ready"}), 503
        if "image" not in request.files:
            return jsonify({"error": "No 'image' file provided"}), 400

        file = request.files["image"]
        data = file.read()
        try:
            tmp_path = _validate_image(data, file.filename)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        top_k = int(request.form.get("top_k", 10))
        threshold = request.form.get("threshold")
        threshold = float(threshold) if threshold else None

        try:
            result = matcher.search(tmp_path, top_k=top_k, threshold=threshold)
            if "error" in result:
                return jsonify(result), 422
            return jsonify(result)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    @app.route("/api/verify", methods=["POST"])
    def verify():
        if matcher is None:
            return jsonify({"error": "Service not ready"}), 503
        if "image1" not in request.files or "image2" not in request.files:
            return jsonify({"error": "Both 'image1' and 'image2' required"}), 400

        data1 = request.files["image1"].read()
        data2 = request.files["image2"].read()
        try:
            tmp1 = _validate_image(data1, request.files["image1"].filename)
            tmp2 = _validate_image(data2, request.files["image2"].filename)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        threshold = request.form.get("threshold")
        threshold = float(threshold) if threshold else None

        try:
            result = matcher.verify(tmp1, tmp2, threshold=threshold)
            if "error" in result:
                return jsonify(result), 422
            return jsonify(result)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        finally:
            for p in [tmp1, tmp2]:
                if os.path.exists(p):
                    os.unlink(p)


# ===========================================================================
# Direct run
# ===========================================================================

if __name__ == "__main__":
    _init_matcher()
    if USE_FASTAPI:
        print(f"\n  Starting FastAPI server on http://{API_HOST}:{API_PORT}")
        print("  Endpoints: /api/health, /api/search, /api/verify\n")
        uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
    else:
        print(f"\n  Starting Flask server on http://{API_HOST}:{API_PORT}")
        print("  Endpoints: /api/health, /api/search, /api/verify\n")
        app.run(host=API_HOST, port=API_PORT, debug=False)
