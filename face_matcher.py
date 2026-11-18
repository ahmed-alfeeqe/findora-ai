"""
Findora AI - Face Matching Engine
==================================
Load the pre-built embeddings database and match new faces against it.
This is the core module that the Node.js backend will call.

Usage:
    # As a script (for testing):
    python face_matcher.py path/to/test_image.jpg

    # As a module:
    from face_matcher import FindoraFaceMatcher
    matcher = FindoraFaceMatcher()
    results = matcher.find_matches("path/to/query.jpg", top_k=5)
"""

import os
import sys
import pickle
import numpy as np
from deepface import DeepFace

# ============================================================
# CONFIGURATION
# ============================================================
EMBEDDINGS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "findora_embeddings.pkl"
)
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"
SIMILARITY_THRESHOLD = 0.55    # Cosine similarity threshold for a "match"


class FindoraFaceMatcher:
    """
    Core face matching engine for Findora.
    Loads embeddings database and finds matches for query images.
    """

    def __init__(self, embeddings_path=None):
        """Load the embeddings database."""
        path = embeddings_path or EMBEDDINGS_FILE
        print(f"[FindoraFaceMatcher] Loading embeddings from {path}...")

        with open(path, "rb") as f:
            self.db = pickle.load(f)

        self.entries = self.db["entries"]
        self.model_name = self.db["model"]
        self.embedding_dim = self.db["embedding_dim"]

        # Pre-compute the embeddings matrix for fast batch comparison
        self.embeddings_matrix = np.array(
            [e["embedding"] for e in self.entries],
            dtype=np.float32
        )
        # L2 normalize for cosine similarity
        norms = np.linalg.norm(self.embeddings_matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1  # avoid division by zero
        self.embeddings_normalized = self.embeddings_matrix / norms

        self.person_names = [e["person_name"] for e in self.entries]

        print(f"[FindoraFaceMatcher] Loaded {len(self.entries)} embeddings "
              f"({self.embedding_dim}D) from {len(set(self.person_names))} persons")

    def extract_embedding(self, img_path):
        """Extract face embedding from a query image."""
        try:
            result = DeepFace.represent(
                img_path=img_path,
                model_name=self.model_name,
                detector_backend=DETECTOR_BACKEND,
                enforce_detection=False,
                align=True
            )
            if result and len(result) > 0:
                return np.array(result[0]["embedding"], dtype=np.float32)
        except Exception as e:
            print(f"[ERROR] Failed to extract embedding: {e}")
        return None

    def cosine_similarity_batch(self, query_embedding):
        """
        Compute cosine similarity between query and ALL embeddings in database.
        Returns array of similarities.
        """
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        similarities = np.dot(self.embeddings_normalized, query_norm)
        return similarities

    def find_matches(self, img_path, top_k=10, threshold=None):
        """
        Find the top-K matching faces for a query image.

        Args:
            img_path:   Path to the query image
            top_k:      Number of top matches to return
            threshold:  Minimum cosine similarity (default: SIMILARITY_THRESHOLD)

        Returns:
            List of dicts with: person_name, similarity, filename, path
        """
        if threshold is None:
            threshold = SIMILARITY_THRESHOLD

        # Extract query embedding
        query_emb = self.extract_embedding(img_path)
        if query_emb is None:
            return {"error": "Could not detect a face in the query image", "matches": []}

        # Compute similarities
        similarities = self.cosine_similarity_batch(query_emb)

        # Get top-K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        matches = []
        for idx in top_indices:
            sim = float(similarities[idx])
            if sim < threshold:
                continue
            matches.append({
                "person_name": self.entries[idx]["person_name"],
                "similarity": round(sim, 4),
                "confidence": f"{sim * 100:.1f}%",
                "filename": self.entries[idx]["filename"],
                "path": self.entries[idx]["path"],
                "is_match": sim >= threshold
            })

        return {
            "query_image": img_path,
            "model": self.model_name,
            "threshold": threshold,
            "total_matches": len(matches),
            "matches": matches
        }

    def verify_pair(self, img1_path, img2_path):
        """
        Verify if two images belong to the same person.

        Returns:
            Dict with verified (bool), similarity, and confidence
        """
        emb1 = self.extract_embedding(img1_path)
        emb2 = self.extract_embedding(img2_path)

        if emb1 is None or emb2 is None:
            return {"error": "Could not detect face in one or both images"}

        # Cosine similarity
        sim = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10))

        return {
            "image_1": img1_path,
            "image_2": img2_path,
            "verified": sim >= SIMILARITY_THRESHOLD,
            "similarity": round(sim, 4),
            "confidence": f"{sim * 100:.1f}%",
            "threshold": SIMILARITY_THRESHOLD,
            "model": self.model_name
        }


# ============================================================
# CLI Testing
# ============================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python face_matcher.py <query_image>           # Find matches")
        print("  python face_matcher.py <image1> <image2>       # Verify pair")
        sys.exit(1)

    matcher = FindoraFaceMatcher()

    if len(sys.argv) == 2:
        # Find matches
        query_path = sys.argv[1]
        print(f"\nSearching for matches for: {query_path}\n")
        results = matcher.find_matches(query_path, top_k=5)

        if "error" in results and results.get("matches") == []:
            print(f"Error: {results['error']}")
        else:
            print(f"Found {results['total_matches']} matches:\n")
            for i, m in enumerate(results["matches"], 1):
                print(f"  #{i}  {m['person_name']:<30s}  "
                      f"Similarity: {m['confidence']}  "
                      f"{'✓ MATCH' if m['is_match'] else '✗'}")

    elif len(sys.argv) == 3:
        # Verify pair
        result = matcher.verify_pair(sys.argv[1], sys.argv[2])
        if "error" in result:
            print(f"Error: {result['error']}")
        else:
            status = "✓ SAME PERSON" if result["verified"] else "✗ DIFFERENT PERSONS"
            print(f"\nResult: {status}")
            print(f"Similarity: {result['confidence']}")
