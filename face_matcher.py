"""
Findora AI — Face Matching Engine
===================================
Core module that loads the embedding database and performs:
  - Face retrieval (1:N search) with identity‑level deduplication.
  - Face verification (1:1 pair comparison).

This module is imported by the API server and test scripts.

Design decisions
----------------
* Uses ArcFace + cosine similarity as the primary matching signal.
* Embeddings are pre‑normalized at build time, so cosine similarity =
  simple dot product — O(N) vectorized NumPy, fast enough for databases
  up to ~100 K without FAISS.
* Similarity scores are raw cosine values in [−1, 1].  They are NOT
  calibrated probabilities.  The API and reports label them as
  "similarity_score" to avoid confusion.
* Search results are **deduplicated by identity**: if the same person
  has multiple images above the threshold, only the best match per
  person is returned (with count of supporting images).

Usage as a module::

    from face_matcher import FindoraFaceMatcher
    matcher = FindoraFaceMatcher()
    result  = matcher.search("query.jpg", top_k=5)
    result  = matcher.verify("img1.jpg", "img2.jpg")
"""

import logging
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List
from collections import defaultdict
import pickle

from config import (
    EMBEDDINGS_DB_FILE, MODEL_NAME, DETECTOR_BACKEND,
    DEFAULT_SIMILARITY_THRESHOLD,
)
from face_processing import extract_embedding, extract_faces_from_image, select_primary_face

logger = logging.getLogger("findora.face_matcher")


class FindoraFaceMatcher:
    """
    Core face matching engine.

    Parameters
    ----------
    embeddings_path : str or Path, optional
        Override the default embeddings database path.
    threshold : float, optional
        Default cosine‑similarity threshold for verification and filtering.
    """

    def __init__(
        self,
        embeddings_path: Optional[str] = None,
        threshold: Optional[float] = None,
    ):
        db_path = Path(embeddings_path) if embeddings_path else EMBEDDINGS_DB_FILE
        if not db_path.is_file():
            raise FileNotFoundError(
                f"Embeddings database not found: {db_path}\n"
                "Run build_embeddings.py first."
            )

        logger.info("Loading embeddings from %s …", db_path)
        with open(db_path, "rb") as f:
            self.db = pickle.load(f)

        self.entries: list = self.db["entries"]
        self.model_name: str = self.db.get("model", MODEL_NAME)
        self.detector: str = self.db.get("detector", DETECTOR_BACKEND)
        self.embedding_dim: int = self.db.get("embedding_dim", 512)
        self.dataset_root: str = self.db.get("dataset_root", "")
        self.threshold: float = threshold or DEFAULT_SIMILARITY_THRESHOLD

        # Build the normalized embedding matrix.
        # Embeddings SHOULD already be L2‑normalized from build_embeddings,
        # but we re‑normalize defensively.
        raw = np.array(
            [self._get_embedding(e) for e in self.entries],
            dtype=np.float32,
        )
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings_matrix = raw / norms   # (N, 512)

        self.person_names = [self._get_person_name(e) for e in self.entries]
        self.unique_persons = set(self.person_names)

        logger.info(
            "Loaded %d embeddings (%d‑D) from %d persons.",
            len(self.entries), self.embedding_dim, len(self.unique_persons),
        )

    # ------------------------------------------------------------------
    # Schema helpers (handle both old "person" and new "person_name" keys)
    # ------------------------------------------------------------------
    @staticmethod
    def _get_person_name(entry: dict) -> str:
        return entry.get("person_name") or entry.get("person", "unknown")

    @staticmethod
    def _get_embedding(entry: dict) -> np.ndarray:
        return entry["embedding"]

    # ------------------------------------------------------------------
    # Embedding extraction for query images
    # ------------------------------------------------------------------
    def _extract_query_embedding(self, img_path: str) -> Optional[np.ndarray]:
        """Extract and L2‑normalize the primary face from a query image."""
        emb = extract_embedding(
            img_path,
            model_name=self.model_name,
            detector_backend=self.detector,
            multi_face_policy="largest",
        )
        return emb  # already normalized by face_processing

    # ------------------------------------------------------------------
    # 1:N Search — identity‑deduplicated
    # ------------------------------------------------------------------
    def search(
        self,
        img_path: str,
        top_k: int = 10,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Search the database for faces matching the query image.

        Returns a dict with:
          - ``query_image``  : str
          - ``faces_detected`` : int (how many faces DeepFace found in query)
          - ``model``        : str
          - ``threshold``    : float
          - ``total_candidates`` : int
          - ``candidates``   : list of identity‑level results, each with:
                person_name, similarity_score, supporting_images (int),
                best_match_filename
        """
        thresh = threshold if threshold is not None else self.threshold

        # Detect all faces in query image
        try:
            faces = extract_faces_from_image(
                img_path, self.model_name, self.detector
            )
        except Exception as exc:
            return {
                "error": f"Failed to process query image: {exc}",
                "query_image": img_path,
                "candidates": [],
            }

        if not faces:
            return {
                "error": "No face detected in the query image.",
                "query_image": img_path,
                "faces_detected": 0,
                "candidates": [],
            }

        primary = select_primary_face(faces, policy="largest")
        query_emb = primary["embedding"]

        # Cosine similarity = dot product (both sides L2‑normalized)
        similarities = self.embeddings_matrix @ query_emb  # (N,)

        # Aggregate by identity: keep the best similarity per person
        identity_best: Dict[str, dict] = {}
        identity_count: Dict[str, int] = defaultdict(int)

        for idx in range(len(self.entries)):
            sim = float(similarities[idx])
            if sim < thresh:
                continue
            name = self.person_names[idx]
            identity_count[name] += 1
            if name not in identity_best or sim > identity_best[name]["similarity_score"]:
                entry = self.entries[idx]
                identity_best[name] = {
                    "person_name": name,
                    "similarity_score": round(sim, 4),
                    "best_match_filename": entry.get("filename", ""),
                    "best_match_rel_path": entry.get("rel_path", entry.get("path", "")),
                }

        # Sort by similarity descending, take top_k identities
        ranked = sorted(
            identity_best.values(),
            key=lambda x: x["similarity_score"],
            reverse=True,
        )[:top_k]

        for r in ranked:
            r["supporting_images"] = identity_count[r["person_name"]]

        return {
            "query_image": img_path,
            "faces_detected": len(faces),
            "model": self.model_name,
            "threshold": thresh,
            "total_candidates": len(ranked),
            "candidates": ranked,
        }

    # ------------------------------------------------------------------
    # 1:1 Verification
    # ------------------------------------------------------------------
    def verify(
        self,
        img1_path: str,
        img2_path: str,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Verify whether two images depict the same person.

        Returns a dict with:
          - ``same_person``      : bool
          - ``similarity_score`` : float (cosine similarity, NOT a probability)
          - ``threshold``        : float
          - ``model``            : str
        """
        thresh = threshold if threshold is not None else self.threshold

        emb1 = self._extract_query_embedding(img1_path)
        emb2 = self._extract_query_embedding(img2_path)

        if emb1 is None:
            return {"error": f"No face detected in image 1: {img1_path}"}
        if emb2 is None:
            return {"error": f"No face detected in image 2: {img2_path}"}

        sim = float(np.dot(emb1, emb2))
        return {
            "image_1": img1_path,
            "image_2": img2_path,
            "same_person": sim >= thresh,
            "similarity_score": round(sim, 4),
            "threshold": thresh,
            "model": self.model_name,
        }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    def info(self) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "detector": self.detector,
            "embedding_dim": self.embedding_dim,
            "total_embeddings": len(self.entries),
            "total_persons": len(self.unique_persons),
            "threshold": self.threshold,
        }


# ============================================================
# CLI
# ============================================================
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)

    matcher = FindoraFaceMatcher()
    print(f"Engine: {matcher.info()}\n")

    if len(sys.argv) == 2:
        result = matcher.search(sys.argv[1], top_k=5)
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            print(f"Top {result['total_candidates']} candidates:\n")
            for i, c in enumerate(result["candidates"], 1):
                print(f"  #{i}  {c['person_name']:<30s}  "
                      f"sim={c['similarity_score']:.4f}  "
                      f"({c['supporting_images']} images)")
    elif len(sys.argv) == 3:
        result = matcher.verify(sys.argv[1], sys.argv[2])
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            status = "SAME PERSON" if result["same_person"] else "DIFFERENT"
            print(f"Result: {status}  (similarity={result['similarity_score']:.4f})")
    else:
        print("Usage:")
        print("  python face_matcher.py <query_image>          # Search")
        print("  python face_matcher.py <image1> <image2>      # Verify")
