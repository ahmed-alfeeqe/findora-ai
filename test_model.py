"""
Findora AI - Interactive Model Testing & Verification
======================================================
Test your trained Face Matching model!

What this script can do:
  1. Auto Demo Test: Runs automatic positive/negative tests + database search.
  2. Compare 2 Images: Check if two photos are the same person.
  3. Search Database: Given 1 photo, search all 13,233 faces for top matches.
  4. Generates a visual result image (test_result.png).

Usage in VS Code:
  - Just run: python test_model.py
  - Or pass custom images:
      python test_model.py "path/to/img1.jpg" "path/to/img2.jpg"
      python test_model.py "path/to/query.jpg"
"""

import os
import sys
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch
import torch.nn as nn
from deepface import DeepFace

# ============================================================
# CONFIGURATION
# ============================================================
BASE_DIR = r"D:\دراسه\مشروع تخرج\findora_ai"
LFW_PATH = r"D:\دراسه\مشروع تخرج\lfw"
DB_FILE = os.path.join(BASE_DIR, "full_lfw_embeddings.pkl")
CACHE_FILE = os.path.join(BASE_DIR, "eval_embeddings_cache.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "best_face_matching_model.pth")
RESULT_IMG = os.path.join(BASE_DIR, "test_result.png")


# ============================================================
# NEURAL NETWORK ARCHITECTURE
# ============================================================
class FindoraMatchingClassifier(nn.Module):
    def __init__(self, input_dim=1025):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# TESTER ENGINE
# ============================================================
class FindoraTester:
    def __init__(self):
        print("[1/3] Loading PyTorch trained model...")
        self.model = FindoraMatchingClassifier(input_dim=1025)
        if os.path.exists(MODEL_PATH):
            state = torch.load(MODEL_PATH, weights_only=True)
            self.model.load_state_dict(state)
            self.model.eval()
            print(f"  [✓] Loaded weights from {os.path.basename(MODEL_PATH)}")
        else:
            print("  [!] Warning: Model weights not found, using Cosine similarity.")

        print("[2/3] Loading Database (13,233 faces)...")
        if os.path.exists(DB_FILE):
            with open(DB_FILE, "rb") as f:
                self.db = pickle.load(f)
            self.entries = self.db["entries"]
            print(f"  [✓] Database ready: {len(self.entries)} faces indexed.")
            # Build fast matrix
            self.embeddings_matrix = np.array([e["embedding"] for e in self.entries], dtype=np.float32)
            norms = np.linalg.norm(self.embeddings_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1
            self.embeddings_normalized = self.embeddings_matrix / norms
        else:
            print("  [!] Database file not found, loading cache...")
            with open(CACHE_FILE, "rb") as f:
                cache = pickle.load(f)
            self.entries = [{"person": os.path.basename(os.path.dirname(k)), "path": k, "embedding": v} for k, v in cache.items()]
            self.embeddings_matrix = np.array([e["embedding"] for e in self.entries], dtype=np.float32)
            norms = np.linalg.norm(self.embeddings_matrix, axis=1, keepdims=True)
            norms[norms == 0] = 1
            self.embeddings_normalized = self.embeddings_matrix / norms

        print("[3/3] Engine ready!\n")

    def extract_embedding(self, img_path):
        """Extract 512-D ArcFace embedding."""
        try:
            res = DeepFace.represent(
                img_path=img_path,
                model_name="ArcFace",
                detector_backend="opencv",
                enforce_detection=False,
                align=True
            )
            if res and len(res) > 0:
                return np.array(res[0]["embedding"], dtype=np.float32)
        except Exception as e:
            print(f"  [!] Error extracting face from {img_path}: {e}")
        return None

    def build_features(self, emb1, emb2):
        diff = np.abs(emb1 - emb2)
        prod = emb1 * emb2
        cosine = np.array([np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10)], dtype=np.float32)
        return np.concatenate([diff, prod, cosine])

    def predict_pair(self, emb1, emb2):
        feat = self.build_features(emb1, emb2)
        feat_t = torch.tensor(feat, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logit = self.model(feat_t)
            prob = torch.sigmoid(logit).item()
        cosine_sim = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10))
        return prob, cosine_sim

    def verify_two_images(self, img1_path, img2_path):
        """Compare two photos directly."""
        print("=" * 65)
        print("  PAIR VERIFICATION TEST")
        print("=" * 65)
        print(f"  Image 1: {os.path.basename(img1_path)}")
        print(f"  Image 2: {os.path.basename(img2_path)}")

        t0 = time.time()
        emb1 = self.extract_embedding(img1_path)
        emb2 = self.extract_embedding(img2_path)

        if emb1 is None or emb2 is None:
            print("  [X] Failed: Could not detect face in one of the images.")
            return

        nn_prob, cosine_sim = self.predict_pair(emb1, emb2)
        elapsed = time.time() - t0

        is_match = (nn_prob >= 0.5) or (cosine_sim >= 0.35)
        decision = "✓ SAME PERSON (MATCH)" if is_match else "✗ DIFFERENT PERSONS (NO MATCH)"

        print("\n  RESULTS:")
        print("  ---------------------------------------------")
        print(f"  Neural Network Match Probability: {nn_prob * 100:.2f}%")
        print(f"  ArcFace Cosine Similarity:        {cosine_sim * 100:.2f}%")
        print(f"  Decision:                         {decision}")
        print(f"  Inference Time:                   {elapsed:.3f} seconds")
        print("=" * 65)

        # Plot comparison
        self.plot_pair_result(img1_path, img2_path, is_match, nn_prob, cosine_sim)

    def search_database(self, query_img_path, top_k=5):
        """Search query image against all 13,233 faces in database."""
        print("=" * 65)
        print("  DATABASE SEARCH (IDENTIFICATION) - 13,233 FACES")
        print("=" * 65)
        print(f"  Query Photo: {os.path.basename(query_img_path)}")

        t0 = time.time()
        query_emb = self.extract_embedding(query_img_path)
        if query_emb is None:
            print("  [X] Could not detect face in query image.")
            return

        # Vector search
        q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        sims = np.dot(self.embeddings_normalized, q_norm)

        # Get top-K
        top_indices = np.argsort(sims)[::-1][:top_k]
        search_time = time.time() - t0

        print(f"\n  Search completed across {len(self.entries)} faces in {search_time:.3f}s!")
        print(f"  Top {top_k} Matches Found:")
        print("  -------------------------------------------------------------")
        print(f"  {'Rank':<5} | {'Person Name':<28} | {'Similarity':<12} | {'Neural Net Conf'}")
        print("  -------------------------------------------------------------")

        results = []
        for rank, idx in enumerate(top_indices, 1):
            cand = self.entries[idx]
            sim = float(sims[idx])
            # Run through NN
            nn_prob, _ = self.predict_pair(query_emb, cand["embedding"])
            results.append((cand, sim, nn_prob))
            print(f"  #{rank:<4} | {cand['person']:<28} | {sim * 100:>6.2f}%      | {nn_prob * 100:>6.2f}%")

        print("=" * 65)

        # Plot query + top match
        self.plot_search_result(query_img_path, results)

    def plot_pair_result(self, img1_path, img2_path, is_match, prob, sim):
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
            ax1.imshow(Image.open(img1_path))
            ax1.set_title("Image 1\n" + os.path.basename(img1_path), fontsize=10)
            ax1.axis('off')

            ax2.imshow(Image.open(img2_path))
            ax2.set_title("Image 2\n" + os.path.basename(img2_path), fontsize=10)
            ax2.axis('off')

            color = "green" if is_match else "red"
            status = "MATCH: SAME PERSON" if is_match else "NO MATCH: DIFFERENT PERSONS"
            fig.suptitle(f"{status}\nNeural Net: {prob*100:.1f}% | Similarity: {sim*100:.1f}%",
                         fontsize=12, fontweight='bold', color=color)

            plt.tight_layout()
            fig.savefig(RESULT_IMG, dpi=130)
            plt.close()
            print(f"  [✓] Visual result saved: {RESULT_IMG}")
        except:
            pass

    def plot_search_result(self, query_img_path, results):
        try:
            top_cand, top_sim, top_prob = results[0]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
            ax1.imshow(Image.open(query_img_path))
            ax1.set_title("Query (Missing Report)\n" + os.path.basename(query_img_path), fontsize=10)
            ax1.axis('off')

            ax2.imshow(Image.open(top_cand["path"]))
            ax2.set_title(f"Best Match: {top_cand['person']}\nSim: {top_sim*100:.1f}% | NN: {top_prob*100:.1f}%", fontsize=10)
            ax2.axis('off')

            fig.suptitle(f"Top Database Match: {top_cand['person']}", fontsize=12, fontweight='bold', color='green')
            plt.tight_layout()
            fig.savefig(RESULT_IMG, dpi=130)
            plt.close()
            print(f"  [✓] Visual result saved: {RESULT_IMG}")
        except:
            pass


# ============================================================
# MAIN
# ============================================================
def main():
    tester = FindoraTester()

    # Case 1: Custom args passed
    if len(sys.argv) == 3:
        tester.verify_two_images(sys.argv[1], sys.argv[2])
    elif len(sys.argv) == 2:
        tester.search_database(sys.argv[1], top_k=5)
    else:
        # Automated Demo Test
        print(">>> RUNNING AUTOMATED COMPREHENSIVE TESTS <<<\n")

        # Test A: True Match (Colin Powell photo 1 vs photo 2)
        p1 = os.path.join(LFW_PATH, "Colin_Powell", "Colin_Powell_0001.jpg")
        p2 = os.path.join(LFW_PATH, "Colin_Powell", "Colin_Powell_0002.jpg")
        print("--- [TEST 1: Positive Pair (Same Person)] ---")
        tester.verify_two_images(p1, p2)

        # Test B: True Non-Match (Colin Powell vs George W Bush)
        p3 = os.path.join(LFW_PATH, "George_W_Bush", "George_W_Bush_0001.jpg")
        print("\n--- [TEST 2: Negative Pair (Different Persons)] ---")
        tester.verify_two_images(p1, p3)

        # Test C: Database Search (Identification across all 13,233 faces)
        print("\n--- [TEST 3: Full Database Search (Query: Colin Powell #10)] ---")
        query_img = os.path.join(LFW_PATH, "Colin_Powell", "Colin_Powell_0010.jpg")
        tester.search_database(query_img, top_k=5)


if __name__ == "__main__":
    main()
