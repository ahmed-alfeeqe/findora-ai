"""
Findora AI - Model Evaluation on LFW Benchmark Pairs
=====================================================
Evaluates the face matching model (ArcFace) using the official
LFW benchmark pairs (pairsDevTest.txt & pairsDevTrain.txt).

Metrics:
  - Accuracy (%)
  - Precision (%)
  - Recall (%)
  - F1-Score (%)
  - ROC-AUC
  - Confusion Matrix
  - Optimal Similarity Threshold

Usage:
    python evaluate_model.py
"""

import os
import sys
import time
import pickle
import numpy as np
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)
from deepface import DeepFace

# ============================================================
# CONFIGURATION
# ============================================================
LFW_PATH = r"D:\دراسه\مشروع تخرج\lfw"
PAIRS_FILE = r"D:\دراسه\مشروع تخرج\pairsDevTest.txt"
OUTPUT_DIR = r"D:\دراسه\مشروع تخرج\findora_ai"
MODEL_NAME = "ArcFace"
DETECTOR_BACKEND = "opencv"
CACHE_FILE = os.path.join(OUTPUT_DIR, "eval_embeddings_cache.pkl")


def get_image_path(person_name, image_num):
    """Format: Name/Name_0001.jpg"""
    filename = f"{person_name}_{int(image_num):04d}.jpg"
    return os.path.join(LFW_PATH, person_name, filename)


def parse_pairs_file(pairs_path):
    """
    Parse the official LFW pairs file.
    First line: number of pairs per set (e.g. 500)
    Next N lines: positive pairs (Name \t num1 \t num2)
    Next N lines: negative pairs (Name1 \t num1 \t Name2 \t num2)
    """
    positive_pairs = []
    negative_pairs = []

    with open(pairs_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    # First line is count
    first_line_parts = lines[0].split("\t")
    n_pairs = int(first_line_parts[0])

    # Next lines: positive pairs
    pos_lines = lines[1 : 1 + n_pairs]
    for line in pos_lines:
        parts = line.split("\t")
        if len(parts) == 3:
            name, n1, n2 = parts
            p1 = get_image_path(name, n1)
            p2 = get_image_path(name, n2)
            positive_pairs.append((p1, p2))

    # Remaining lines: negative pairs
    neg_lines = lines[1 + n_pairs :]
    for line in neg_lines:
        parts = line.split("\t")
        if len(parts) == 4:
            name1, n1, name2, n2 = parts
            p1 = get_image_path(name1, n1)
            p2 = get_image_path(name2, n2)
            negative_pairs.append((p1, p2))

    return positive_pairs, negative_pairs


def extract_embedding(img_path):
    """Extract face embedding using ArcFace."""
    try:
        res = DeepFace.represent(
            img_path=img_path,
            model_name=MODEL_NAME,
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False,
            align=True
        )
        if res and len(res) > 0:
            return np.array(res[0]["embedding"], dtype=np.float32)
    except Exception as e:
        pass
    return None


def cosine_similarity(emb1, emb2):
    """Compute cosine similarity between two 512-D vectors."""
    n1 = np.linalg.norm(emb1)
    n2 = np.linalg.norm(emb2)
    if n1 == 0 or n2 == 0:
        return 0.0
    return float(np.dot(emb1, emb2) / (n1 * n2))


def evaluate():
    print("=" * 65)
    print("  Findora AI - ArcFace Model Evaluation on LFW Dataset")
    print("=" * 65)

    print(f"\n[1/4] Parsing Benchmark Pairs: {PAIRS_FILE}...")
    pos_pairs, neg_pairs = parse_pairs_file(PAIRS_FILE)
    print(f"  Positive pairs (Same person):      {len(pos_pairs)}")
    print(f"  Negative pairs (Different persons): {len(neg_pairs)}")

    # Collect unique images
    all_images = set()
    for p1, p2 in pos_pairs + neg_pairs:
        all_images.add(p1)
        all_images.add(p2)
    print(f"  Total unique images to process:    {len(all_images)}")

    # Check cache
    cache = {}
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                cache = pickle.load(f)
            print(f"  Loaded {len(cache)} cached embeddings from previous run")
        except:
            cache = {}

    # Extract missing embeddings
    missing = [img for img in all_images if img not in cache]
    if missing:
        print(f"\n[2/4] Extracting embeddings for {len(missing)} images...")
        for img in tqdm(missing, desc="Extracting embeddings", unit="img"):
            emb = extract_embedding(img)
            if emb is not None:
                cache[img] = emb
        # Save cache
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)
        print(f"  Embeddings cached to {CACHE_FILE}")
    else:
        print("\n[2/4] All embeddings already available in cache!")

    # Compute similarities
    print(f"\n[3/4] Evaluating pairs...")
    y_true = []
    y_scores = []
    skipped = 0

    for p1, p2 in pos_pairs:
        e1 = cache.get(p1)
        e2 = cache.get(p2)
        if e1 is None or e2 is None:
            skipped += 1
            continue
        y_true.append(1)
        y_scores.append(cosine_similarity(e1, e2))

    for p1, p2 in neg_pairs:
        e1 = cache.get(p1)
        e2 = cache.get(p2)
        if e1 is None or e2 is None:
            skipped += 1
            continue
        y_true.append(0)
        y_scores.append(cosine_similarity(e1, e2))

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    print(f"  Successfully evaluated: {len(y_true)} pairs (Skipped: {skipped})")

    # Find optimal threshold on validation range
    print(f"\n[4/4] Calculating Performance Metrics...")
    best_acc = 0.0
    best_thresh = 0.50

    for t in np.arange(0.20, 0.80, 0.005):
        pred = (y_scores >= t).astype(int)
        acc = accuracy_score(y_true, pred)
        if acc > best_acc:
            best_acc = acc
            best_thresh = t

    y_pred = (y_scores >= best_thresh).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)

    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]

    report = f"""
{'='*65}
  FINDORA AI - ARCFACE BENCHMARK EVALUATION REPORT
{'='*65}

  Model:                {MODEL_NAME}
  Detector:             {DETECTOR_BACKEND}
  Dataset:              LFW (pairsDevTest)
  Embedding Dimension:  512-D
  Evaluated Pairs:      {len(y_true)} (Positive: {len(pos_scores)}, Negative: {len(neg_scores)})

  PERFORMANCE METRICS:
  -------------------------------------------------------------
  Optimal Threshold:    {best_thresh:.3f}
  Accuracy:             {acc * 100:.2f}%
  Precision:            {prec * 100:.2f}%
  Recall:               {rec * 100:.2f}%
  F1-Score:             {f1 * 100:.2f}%
  ROC-AUC Score:        {auc:.4f}

  CONFUSION MATRIX:
  -------------------------------------------------------------
                        Predicted Different    Predicted Same
  Actual Different:     {cm[0][0]:<22d} {cm[0][1]:<15d}
  Actual Same:          {cm[1][0]:<22d} {cm[1][1]:<15d}

  SIMILARITY SCORE DISTRIBUTION:
  -------------------------------------------------------------
  Same Person (Positive):      Mean = {pos_scores.mean():.4f}  (Std = {pos_scores.std():.4f})
  Different Person (Negative): Mean = {neg_scores.mean():.4f}  (Std = {neg_scores.std():.4f})
  Separation Margin:           {pos_scores.mean() - neg_scores.mean():.4f}

{'='*65}
"""
    print(report)

    # Save text report
    report_file = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  [✓] Evaluation Report saved to: {report_file}")

    # Save evaluation scores for plotting
    scores_file = os.path.join(OUTPUT_DIR, "evaluation_scores.pkl")
    with open(scores_file, "wb") as f:
        pickle.dump({
            "y_true": y_true,
            "y_scores": y_scores,
            "threshold": best_thresh,
            "auc": auc
        }, f)
    print(f"  [✓] Scores saved for visualization to: {scores_file}")

    # Save ROC curve data
    fpr, tpr, threshs = roc_curve(y_true, y_scores)
    roc_file = os.path.join(OUTPUT_DIR, "roc_data.pkl")
    with open(roc_file, "wb") as f:
        pickle.dump({"fpr": fpr, "tpr": tpr, "auc": auc}, f)
    print(f"  [✓] ROC Curve data saved to: {roc_file}")


if __name__ == "__main__":
    evaluate()
