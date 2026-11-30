"""
Findora AI — Configuration Module
===================================
Central configuration for all AI pipeline modules.
Paths, model settings, and thresholds live here.
"""

import os
from pathlib import Path

# ============================================================
# PATH RESOLUTION (Portable — no hardcoded machine paths)
# ============================================================

# Project root: directory containing this file
PROJECT_ROOT = Path(__file__).resolve().parent

# LFW dataset: check env var, then common relative locations
def _resolve_lfw_path():

    """Find the LFW dataset directory using env if user set it"""
    env = os.environ.get("LFW_DATA_DIR")
    if env:
        if not Path(env).is_dir():
            raise FileNotFoundError(
                f"LFW_DATA_DIR points to an invalid directory: {Path(env)}"
            )        
        return Path(env).resolve()

    candidates = [
        PROJECT_ROOT / "raw" / "lfw",
        PROJECT_ROOT / "data" / "raw" / "lfw",
        PROJECT_ROOT / "lfw",
        PROJECT_ROOT / "data" / "lfw",
        PROJECT_ROOT.parent / "lfw",
        PROJECT_ROOT.parent / "raw" / "lfw",
    ]
    for c in candidates:
        if c.is_dir():
            return c.resolve()
        
    #Fallback — won't crash at import time; individual scripts will - report the error when they actually need the dataset.
    return PROJECT_ROOT / "lfw"


LFW_PATH = _resolve_lfw_path()

# LFW pairs protocol files
def _resolve_pairs_file(name: str):
    """Find an LFW pairs file (pairsDevTrain.txt, pairsDevTest.txt)."""
    candidates = [
        PROJECT_ROOT / "raw" / name,
        LFW_PATH.parent / name,
        PROJECT_ROOT / name
    ]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    return LFW_PATH.parent / name


PAIRS_DEV_TRAIN = _resolve_pairs_file("pairsDevTrain.txt")
PAIRS_DEV_TEST = _resolve_pairs_file("pairsDevTest.txt")

# =======================================
# OUTPUT FILES
# ============================================================
EMBEDDINGS_DB_FILE = PROJECT_ROOT / "findora_embeddings.pkl"
EMBEDDINGS_CACHE_FILE = PROJECT_ROOT / "eval_embeddings_cache.pkl"
MODEL_WEIGHTS_FILE = PROJECT_ROOT / "best_face_matching_model.pth"

# ============================================================
# MODEL SETTINGS
# ============================================================
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"
EMBEDDING_DIM = 512

# ============================================================
# MATCHING THRESHOLDS
# ============================================================
# Default cosine‑similarity threshold for verification.
# This is updated after proper threshold selection on the dev‑train split.
DEFAULT_SIMILARITY_THRESHOLD = 0.30

# ============================================================
# API SETTINGS
# ============================================================
API_HOST = "0.0.0.0"
API_PORT = 5000
