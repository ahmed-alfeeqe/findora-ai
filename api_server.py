"""
Findora AI - Flask API Server
===============================
REST API that wraps the face matching engine for the Node.js backend.

Endpoints:
    POST /api/match      - Find matching faces for an uploaded image
    POST /api/verify     - Verify if two images are the same person
    GET  /api/health     - Health check

Usage:
    python api_server.py
    
    Then from Node.js backend:
    POST http://localhost:5000/api/match
    Body: multipart/form-data with "image" field
"""

import os
import sys
import json
import tempfile
from flask import Flask, request, jsonify
from face_matcher import FindoraFaceMatcher

app = Flask(__name__)
matcher = None  # Loaded on startup


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": matcher.model_name if matcher else "not loaded",
        "total_embeddings": len(matcher.entries) if matcher else 0
    })


@app.route("/api/match", methods=["POST"])
def match():
    """
    Find matching faces.
    
    Request: multipart/form-data
        - image: the query image file
        - top_k: (optional) number of results, default 10
        - threshold: (optional) min similarity, default 0.55
    
    Response: JSON with matches list
    """
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    top_k = int(request.form.get("top_k", 10))
    threshold = float(request.form.get("threshold", 0.55))

    # Save temporarily
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    file.save(tmp.name)
    tmp.close()

    try:
        results = matcher.find_matches(tmp.name, top_k=top_k, threshold=threshold)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp.name)


@app.route("/api/verify", methods=["POST"])
def verify():
    """
    Verify if two images are the same person.
    
    Request: multipart/form-data
        - image1: first image
        - image2: second image
    
    Response: JSON with verification result
    """
    if "image1" not in request.files or "image2" not in request.files:
        return jsonify({"error": "Both image1 and image2 are required"}), 400

    tmp1 = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmp2 = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)

    request.files["image1"].save(tmp1.name)
    request.files["image2"].save(tmp2.name)
    tmp1.close()
    tmp2.close()

    try:
        result = matcher.verify_pair(tmp1.name, tmp2.name)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.unlink(tmp1.name)
        os.unlink(tmp2.name)


if __name__ == "__main__":
    print("Loading Findora AI Face Matcher...")
    matcher = FindoraFaceMatcher()
    print("\nStarting API server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
