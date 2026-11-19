"""
Findora AI - Interactive Model Testing & Verification
======================================================
Tests the production Face Matching Engine (ArcFace + Cosine Similarity).

Features:
  1. Auto Demo Test: Runs automatic positive/negative verification + 1:N database search.
  2. 1:1 Verification: Compares two photos directly.
  3. 1:N Search: Searches query image against the full database (identity-deduplicated).
  4. Generates visual comparison (test_result.png).

Usage:
  python test_model.py
  python test_model.py <image1> <image2>
  python test_model.py <query_image>
"""

import os
import sys
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from config import PROJECT_ROOT, LFW_PATH, DEFAULT_SIMILARITY_THRESHOLD
from face_matcher import FindoraFaceMatcher

RESULT_IMG = PROJECT_ROOT / "test_result.png"


class FindoraTester:
    def __init__(self):
        print("[1/2] Initializing Findora Face Matcher Engine...")
        self.matcher = FindoraFaceMatcher()
        info = self.matcher.info()
        print(f"  [✓] Database Loaded: {info['total_embeddings']} faces ({info['total_persons']} unique persons)")
        print(f"  [✓] Model: {info['model']} | Detector: {info['detector']} | Dim: {info['embedding_dim']}D")
        print(f"  [✓] Production Threshold: {info['threshold']:.3f}")
        print("[2/2] Engine ready!\n")

    def verify_two_images(self, img1_path, img2_path):
        print("=" * 65)
        print("  PAIR VERIFICATION TEST")
        print("=" * 65)
        print(f"  Image 1: {Path(img1_path).name}")
        print(f"  Image 2: {Path(img2_path).name}")

        t0 = time.time()
        res = self.matcher.verify(img1_path, img2_path)
        elapsed = time.time() - t0

        if "error" in res:
            print(f"  [X] Failed: {res['error']}")
            return

        is_match = res["same_person"]
        sim = res["similarity_score"]
        thresh = res["threshold"]
        decision = "✓ SAME PERSON (MATCH)" if is_match else "✗ DIFFERENT PERSONS (NO MATCH)"

        print("\n  RESULTS:")
        print("  ---------------------------------------------")
        print(f"  Cosine Similarity Score:  {sim:.4f}")
        print(f"  Operating Threshold:      {thresh:.4f}")
        print(f"  Decision:                 {decision}")
        print(f"  Inference Time:           {elapsed:.3f} seconds")
        print("=" * 65)

        self._plot_pair_result(img1_path, img2_path, is_match, sim, thresh)

    def search_database(self, query_img_path, top_k=5):
        print("=" * 65)
        print(f"  DATABASE SEARCH (1:N RETRIEVAL) - {len(self.matcher.entries):,} FACES")
        print("=" * 65)
        print(f"  Query Photo: {Path(query_img_path).name}")

        t0 = time.time()
        res = self.matcher.search(query_img_path, top_k=top_k)
        elapsed = time.time() - t0

        if "error" in res:
            print(f"  [X] Failed: {res['error']}")
            return

        candidates = res["candidates"]
        print(f"\n  Search completed across {len(self.matcher.entries)} faces in {elapsed:.3f}s!")
        print(f"  Top {len(candidates)} Distinct Candidates Found (Threshold: {res['threshold']:.3f}):")
        print("  -------------------------------------------------------------------------")
        print(f"  {'Rank':<5} | {'Person Name':<28} | {'Similarity':<12} | {'Supporting Imgs'}")
        print("  -------------------------------------------------------------------------")

        for rank, cand in enumerate(candidates, 1):
            print(f"  #{rank:<4} | {cand['person_name']:<28} | {cand['similarity_score']:<12.4f} | {cand['supporting_images']} image(s)")

        print("=" * 65)
        if candidates:
            self._plot_search_result(query_img_path, candidates[0])

    def _plot_pair_result(self, img1_path, img2_path, is_match, sim, thresh):
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
            ax1.imshow(Image.open(img1_path))
            ax1.set_title("Image 1\n" + Path(img1_path).name, fontsize=10)
            ax1.axis('off')

            ax2.imshow(Image.open(img2_path))
            ax2.set_title("Image 2\n" + Path(img2_path).name, fontsize=10)
            ax2.axis('off')

            color = "green" if is_match else "red"
            status = "MATCH: SAME PERSON" if is_match else "NO MATCH: DIFFERENT PERSONS"
            fig.suptitle(f"{status}\nCosine Similarity: {sim:.4f} (Threshold: {thresh:.3f})",
                         fontsize=12, fontweight='bold', color=color)

            plt.tight_layout()
            fig.savefig(RESULT_IMG, dpi=130)
            plt.close()
            print(f"  [✓] Visual result saved: {RESULT_IMG}")
        except Exception as e:
            print(f"  [!] Plotting warning: {e}")

    def _plot_search_result(self, query_img_path, top_cand):
        try:
            # Resolve candidate path
            cand_rel = top_cand.get("best_match_rel_path", "")
            cand_path = LFW_PATH / cand_rel if cand_rel else None

            if not cand_path or not cand_path.is_file():
                return

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
            ax1.imshow(Image.open(query_img_path))
            ax1.set_title("Query Image\n" + Path(query_img_path).name, fontsize=10)
            ax1.axis('off')

            ax2.imshow(Image.open(cand_path))
            ax2.set_title(f"Top Match: {top_cand['person_name']}\nSim: {top_cand['similarity_score']:.4f} ({top_cand['supporting_images']} imgs)", fontsize=10)
            ax2.axis('off')

            fig.suptitle(f"Top Database Match: {top_cand['person_name']}", fontsize=12, fontweight='bold', color='green')
            plt.tight_layout()
            fig.savefig(RESULT_IMG, dpi=130)
            plt.close()
            print(f"  [✓] Visual result saved: {RESULT_IMG}")
        except Exception as e:
            print(f"  [!] Plotting warning: {e}")


def main():
    tester = FindoraTester()

    if len(sys.argv) == 3:
        tester.verify_two_images(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        tester.search_database(sys.argv[1], top_k=5)
    else:
        print(">>> RUNNING AUTOMATED COMPREHENSIVE VERIFICATION & SEARCH TESTS <<<\n")

        # Test A: True Positive
        p1 = LFW_PATH / "Colin_Powell" / "Colin_Powell_0001.jpg"
        p2 = LFW_PATH / "Colin_Powell" / "Colin_Powell_0002.jpg"
        print("--- [TEST 1: Positive Pair (Same Person)] ---")
        tester.verify_two_images(str(p1), str(p2))

        # Test B: True Negative
        p3 = LFW_PATH / "George_W_Bush" / "George_W_Bush_0001.jpg"
        print("\n--- [TEST 2: Negative Pair (Different Persons)] ---")
        tester.verify_two_images(str(p1), str(p3))

        # Test C: Database Search
        print("\n--- [TEST 3: Full Database Search (Query: Colin Powell #10)] ---")
        query_img = LFW_PATH / "Colin_Powell" / "Colin_Powell_0010.jpg"
        tester.search_database(str(query_img), top_k=5)


if __name__ == "__main__":
    main()
