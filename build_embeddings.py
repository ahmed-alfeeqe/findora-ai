"""
Findora AI — Embedding Database Builder
=========================================
Processes the LFW dataset (or any person‑folder dataset) and produces a
single, consistent embedding database used by all downstream modules.

Features:
  - Resumable: caches individual embeddings so interrupted runs continue.
  - L2‑normalized embeddings for direct cosine‑similarity via dot product.
  - Consistent schema shared with face_matcher, evaluate_model, api_server.
  - Portable paths — stores *relative* paths inside the database.

Usage:
    python build_embeddings.py
"""

import os
import sys
import time
import pickle
import logging
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Project imports
from config import (
    PROJECT_ROOT, LFW_PATH, EMBEDDINGS_DB_FILE, EMBEDDINGS_CACHE_FILE,
    MODEL_NAME, DETECTOR_BACKEND, EMBEDDING_DIM,
)
from face_processing import extract_embedding

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("findora.build_embeddings")

# ============================================================
# Shared Database Schema
# ============================================================
# Every entry in the database follows this schema:
#
#   {
#       "person_name" : str,          # e.g. "Colin_Powell"
#       "filename"    : str,          # e.g. "Colin_Powell_0001.jpg"
#       "rel_path"    : str,          # relative to dataset root
#       "embedding"   : np.ndarray,   # 512‑D, L2‑normalized float32
#   }
#
# The top‑level database dict:
#   {
#       "model"         : str,
#       "detector"      : str,
#       "embedding_dim" : int,
#       "dataset_root"  : str,       # absolute path at build time (informational)
#       "total_images"  : int,
#       "total_persons" : int,
#       "entries"       : list[dict],
#   }
#


def collect_images(dataset_path: Path):
    """Yield (person_name, filename, full_path) for every image."""
    for person_dir in sorted(dataset_path.iterdir()):
        if not person_dir.is_dir():
            continue
        person_name = person_dir.name
        for img_file in sorted(person_dir.iterdir()):
            if img_file.suffix.lower() in (".jpg", ".jpeg", ".png"):
                yield person_name, img_file.name, str(img_file)


def load_cache(cache_path: Path) -> dict:
    """Load the embedding cache (path → embedding), or return empty dict."""
    if cache_path.is_file():
        try:
            with open(cache_path, "rb") as f:
                cache = pickle.load(f)
            logger.info("Loaded %d cached embeddings.", len(cache))
            return cache
        except Exception as exc:
            logger.warning("Cache load failed (%s), starting fresh.", exc)
    return {}


def save_cache(cache: dict, cache_path: Path):
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)


def build():
    dataset_path = Path(LFW_PATH)
    if not dataset_path.is_dir():
        logger.error("Dataset not found at %s", dataset_path)
        logger.error("Set the LFW_DATA_DIR env var or place the dataset next to the project.")
        sys.exit(1)

    print("=" * 65)
    print("  Findora AI — Building Face Embeddings Database")
    print("=" * 65)
    print(f"  Model     : {MODEL_NAME}")
    print(f"  Detector  : {DETECTOR_BACKEND}")
    print(f"  Dataset   : {dataset_path}")
    print("=" * 65)

    # Collect all images
    images = list(collect_images(dataset_path))
    total = len(images)
    persons = len(set(pn for pn, _, _ in images))
    print(f"\n  Found {total} images of {persons} persons.\n")

    # Load cache
    cache = load_cache(EMBEDDINGS_CACHE_FILE)

    # Extract missing
    missing = [(pn, fn, fp) for pn, fn, fp in images if fp not in cache]
    if missing:
        print(f"  Extracting embeddings for {len(missing)} new images...")
        start = time.time()
        successes = 0
        failures = 0
        for i, (pn, fn, fp) in enumerate(tqdm(missing, desc="Extracting", unit="img"), 1):
            emb = extract_embedding(fp, MODEL_NAME, DETECTOR_BACKEND)
            if emb is not None:
                cache[fp] = emb
                successes += 1
            else:
                failures += 1
                logger.debug("No face detected: %s", fp)

            # Periodic save every 500 images
            if i % 500 == 0:
                save_cache(cache, EMBEDDINGS_CACHE_FILE)

        save_cache(cache, EMBEDDINGS_CACHE_FILE)
        elapsed = time.time() - start
        print(f"  Extracted {successes} / {len(missing)} in {elapsed:.1f}s "
              f"({failures} failures).")
    else:
        print("  All embeddings already cached — skipping extraction.")

    # Build database
    entries = []
    for person_name, filename, full_path in images:
        emb = cache.get(full_path)
        if emb is None:
            continue
        rel = os.path.relpath(full_path, str(dataset_path))
        entries.append({
            "person_name": person_name,
            "filename": filename,
            "rel_path": rel,
            "embedding": emb,
        })

    db = {
        "model": MODEL_NAME,
        "detector": DETECTOR_BACKEND,
        "embedding_dim": EMBEDDING_DIM,
        "dataset_root": str(dataset_path),
        "total_images": len(entries),
        "total_persons": len(set(e["person_name"] for e in entries)),
        "entries": entries,
    }

    with open(EMBEDDINGS_DB_FILE, "wb") as f:
        pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = EMBEDDINGS_DB_FILE.stat().st_size / (1024 * 1024)

    print(f"\n  Database saved: {EMBEDDINGS_DB_FILE}")
    print(f"  → {len(entries)} embeddings, {db['total_persons']} persons, {size_mb:.1f} MB")
    print("  DONE ✓\n")


if __name__ == "__main__":
    build()
