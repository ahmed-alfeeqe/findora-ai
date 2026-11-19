"""
Findora AI — Model Evaluation (LFW Benchmark)
================================================
Sound evaluation methodology:

1. **Threshold selection** on ``pairsDevTrain.txt`` (1 100 pos + 1 100 neg).
2. **Final evaluation** on ``pairsDevTest.txt``  (500 pos + 500 neg).
   The threshold is FIXED before touching the test set.
3. Both **verification** and **retrieval** metrics are reported.

Verification metrics:
    Accuracy, Precision, Recall, F1, ROC‑AUC, FPR, FNR, Confusion Matrix.

Retrieval metrics (gallery/probe on the test‑set persons with ≥2 images):
    Rank‑1 accuracy, Recall@K.

Usage:
    python evaluate_model.py
"""

import os
import sys
import time
import pickle
import logging
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    PROJECT_ROOT, LFW_PATH, PAIRS_DEV_TRAIN, PAIRS_DEV_TEST,
    EMBEDDINGS_CACHE_FILE, MODEL_NAME, DETECTOR_BACKEND,
)
from face_processing import extract_embedding

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger("findora.evaluate")


# ============================================================
# LFW Pairs Parsing
# ============================================================

def _image_path(person: str, num: int) -> str:
    return str(LFW_PATH / person / f"{person}_{int(num):04d}.jpg")


def parse_pairs(pairs_path: Path):
    """Parse an LFW pairs file → (positive_pairs, negative_pairs)."""
    with open(pairs_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    n = int(lines[0].split("\t")[0])
    pos, neg = [], []

    for line in lines[1 : 1 + n]:
        parts = line.split("\t")
        if len(parts) == 3:
            pos.append((_image_path(parts[0], parts[1]),
                        _image_path(parts[0], parts[2])))

    for line in lines[1 + n :]:
        parts = line.split("\t")
        if len(parts) == 4:
            neg.append((_image_path(parts[0], parts[1]),
                        _image_path(parts[2], parts[3])))

    return pos, neg


# ============================================================
# Embedding Cache
# ============================================================

def _load_cache() -> dict:
    if EMBEDDINGS_CACHE_FILE.is_file():
        try:
            with open(EMBEDDINGS_CACHE_FILE, "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return {}


def _save_cache(cache: dict):
    with open(EMBEDDINGS_CACHE_FILE, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)


def _ensure_embeddings(pairs, cache: dict) -> dict:
    """Extract any missing embeddings and update the cache in‑place."""
    all_imgs = set()
    for a, b in pairs:
        all_imgs.add(a)
        all_imgs.add(b)

    missing = [p for p in all_imgs if p not in cache]
    if missing:
        logger.info("Extracting %d missing embeddings …", len(missing))
        from tqdm import tqdm
        for img in tqdm(missing, desc="Extracting", unit="img"):
            emb = extract_embedding(img, MODEL_NAME, DETECTOR_BACKEND)
            if emb is not None:
                cache[img] = emb
        _save_cache(cache)
    return cache


# ============================================================
# Scoring
# ============================================================

def _compute_scores(pairs, labels_int, cache):
    """Return (y_true, y_scores) arrays, skipping pairs without embeddings."""
    y_true, y_scores = [], []
    skipped = 0
    for (p1, p2), label in zip(pairs, labels_int):
        e1 = cache.get(p1)
        e2 = cache.get(p2)
        if e1 is None or e2 is None:
            skipped += 1
            continue
        # Both embeddings are L2‑normalized → dot = cosine sim
        y_true.append(label)
        y_scores.append(float(np.dot(e1, e2)))
    return np.array(y_true), np.array(y_scores), skipped


# ============================================================
# Threshold Selection (dev‑train split ONLY)
# ============================================================

def select_threshold(y_true, y_scores):
    """Grid‑search for the threshold that maximises accuracy on the
    dev‑train split.  This is the standard LFW protocol."""
    best_acc, best_t = 0.0, 0.30
    for t in np.arange(0.05, 0.80, 0.005):
        acc = accuracy_score(y_true, (y_scores >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return best_t, best_acc


# ============================================================
# Retrieval Evaluation (gallery / probe)
# ============================================================

def _retrieval_evaluation(cache: dict, test_persons: set):
    """
    For each person with ≥2 images in the cache *and* in test_persons,
    use image #1 as gallery, image #2+ as probes, and check Rank‑1
    and Recall@K.

    If test_persons is empty, we use *all* persons with ≥2 cached images
    instead (open‑set evaluation on the full dataset).
    """
    # Group cached images by person
    person_imgs = defaultdict(list)
    for path, emb in cache.items():
        person = Path(path).parent.name
        if test_persons and person not in test_persons:
            continue
        person_imgs[person].append((path, emb))

    # Keep only persons with ≥2 images
    eligible = {p: imgs for p, imgs in person_imgs.items() if len(imgs) >= 2}
    if len(eligible) < 2:
        return None

    # Build gallery (first image) and probes (remaining)
    gallery_names, gallery_embs = [], []
    probes = []  # (person_name, embedding)
    for person, imgs in eligible.items():
        imgs_sorted = sorted(imgs, key=lambda x: x[0])
        gallery_names.append(person)
        gallery_embs.append(imgs_sorted[0][1])
        for _, emb in imgs_sorted[1:]:
            probes.append((person, emb))

    gallery_matrix = np.array(gallery_embs, dtype=np.float32)  # (G, 512)
    # Normalize defensively
    norms = np.linalg.norm(gallery_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1
    gallery_matrix = gallery_matrix / norms

    rank1_correct = 0
    recall_at_5 = 0
    total_probes = len(probes)

    for true_name, probe_emb in probes:
        probe_norm = probe_emb / (np.linalg.norm(probe_emb) + 1e-10)
        sims = gallery_matrix @ probe_norm
        ranked_indices = np.argsort(sims)[::-1]

        # Rank‑1
        if gallery_names[ranked_indices[0]] == true_name:
            rank1_correct += 1

        # Recall@5
        top5_names = [gallery_names[i] for i in ranked_indices[:5]]
        if true_name in top5_names:
            recall_at_5 += 1

    return {
        "gallery_size": len(gallery_names),
        "num_probes": total_probes,
        "rank1_accuracy": rank1_correct / total_probes if total_probes else 0,
        "recall_at_5": recall_at_5 / total_probes if total_probes else 0,
    }


# ============================================================
# Plotting
# ============================================================

def _plot_roc(fpr, tpr, auc_val, save_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, "b-", linewidth=2, label=f"ArcFace (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve — LFW pairsDevTest", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_distributions(pos_scores, neg_scores, threshold, save_path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(neg_scores, bins=60, alpha=0.6, label="Different persons", color="red", density=True)
    ax.hist(pos_scores, bins=60, alpha=0.6, label="Same person", color="green", density=True)
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5,
               label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Cosine Similarity", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Score Distribution — LFW", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm, save_path):
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Different", "Same"])
    ax.set_yticklabels(["Different", "Same"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14)
    ax.set_title("Confusion Matrix — LFW pairsDevTest")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def evaluate():
    print("=" * 65)
    print("  Findora AI — ArcFace Evaluation on LFW Benchmark")
    print("=" * 65)

    # ----------------------------------------------------------
    # Step 1: Parse pairs
    # ----------------------------------------------------------
    if not PAIRS_DEV_TRAIN.is_file():
        logger.error("Dev‑train pairs file not found: %s", PAIRS_DEV_TRAIN)
        sys.exit(1)
    if not PAIRS_DEV_TEST.is_file():
        logger.error("Dev‑test pairs file not found: %s", PAIRS_DEV_TEST)
        sys.exit(1)

    train_pos, train_neg = parse_pairs(PAIRS_DEV_TRAIN)
    test_pos, test_neg = parse_pairs(PAIRS_DEV_TEST)

    print(f"\n  Dev‑Train: {len(train_pos)} pos + {len(train_neg)} neg = "
          f"{len(train_pos) + len(train_neg)} pairs")
    print(f"  Dev‑Test:  {len(test_pos)} pos + {len(test_neg)} neg = "
          f"{len(test_pos) + len(test_neg)} pairs")

    # ----------------------------------------------------------
    # Step 2: Ensure embeddings
    # ----------------------------------------------------------
    cache = _load_cache()
    all_pairs = train_pos + train_neg + test_pos + test_neg
    cache = _ensure_embeddings(all_pairs, cache)

    # ----------------------------------------------------------
    # Step 3: Select threshold on DEV‑TRAIN (never touches test)
    # ----------------------------------------------------------
    print("\n[1/3] Selecting threshold on dev‑train split …")
    train_pairs = train_pos + train_neg
    train_labels = [1] * len(train_pos) + [0] * len(train_neg)
    y_train, s_train, skip_train = _compute_scores(train_pairs, train_labels, cache)
    threshold, train_acc = select_threshold(y_train, s_train)
    print(f"  → Selected threshold = {threshold:.3f}  (dev‑train acc = {train_acc*100:.2f}%)")

    # ----------------------------------------------------------
    # Step 4: Final evaluation on DEV‑TEST (threshold is FIXED)
    # ----------------------------------------------------------
    print("\n[2/3] Evaluating on dev‑test split (threshold locked) …")
    test_pairs = test_pos + test_neg
    test_labels = [1] * len(test_pos) + [0] * len(test_neg)
    y_true, y_scores, skip_test = _compute_scores(test_pairs, test_labels, cache)

    y_pred = (y_scores >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc_val = roc_auc_score(y_true, y_scores)
    cm = confusion_matrix(y_true, y_pred)

    tn, fp, fn, tp = cm.ravel()
    fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0
    fnr_val = fn / (fn + tp) if (fn + tp) > 0 else 0

    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]

    # ----------------------------------------------------------
    # Step 5: Retrieval evaluation
    # ----------------------------------------------------------
    print("\n[3/3] Retrieval evaluation (gallery / probe) …")
    # Identify persons in the test set
    test_persons = set()
    for a, b in test_pos + test_neg:
        test_persons.add(Path(a).parent.name)
        test_persons.add(Path(b).parent.name)
    retrieval = _retrieval_evaluation(cache, test_persons)

    # ----------------------------------------------------------
    # Report
    # ----------------------------------------------------------
    retrieval_block = ""
    if retrieval:
        retrieval_block = f"""
  RETRIEVAL METRICS (gallery/probe on test persons):
  -------------------------------------------------------------
  Gallery Size:         {retrieval['gallery_size']}
  Number of Probes:     {retrieval['num_probes']}
  Rank‑1 Accuracy:      {retrieval['rank1_accuracy']*100:.2f}%
  Recall@5:             {retrieval['recall_at_5']*100:.2f}%
"""
    else:
        retrieval_block = "\n  RETRIEVAL: Not enough eligible persons for gallery/probe.\n"

    report = f"""
{'='*65}
  FINDORA AI — ARCFACE EVALUATION REPORT
{'='*65}

  Model:                {MODEL_NAME}
  Detector:             {DETECTOR_BACKEND}
  Embedding Dimension:  512‑D

  Threshold Selection:  pairsDevTrain ({len(y_train)} pairs)
  Final Evaluation:     pairsDevTest  ({len(y_true)} pairs)
  Skipped (test):       {skip_test}

  Selected Threshold:   {threshold:.3f}
  (dev‑train accuracy:  {train_acc*100:.2f}%)

  VERIFICATION METRICS (pairsDevTest):
  -------------------------------------------------------------
  Accuracy:             {acc*100:.2f}%
  Precision:            {prec*100:.2f}%
  Recall:               {rec*100:.2f}%
  F1‑Score:             {f1*100:.2f}%
  ROC‑AUC:              {auc_val:.4f}
  False Positive Rate:  {fpr_val*100:.2f}%
  False Negative Rate:  {fnr_val*100:.2f}%

  CONFUSION MATRIX:
  -------------------------------------------------------------
                        Predicted Different    Predicted Same
  Actual Different:     {tn:<22d} {fp:<15d}
  Actual Same:          {fn:<22d} {tp:<15d}

  SCORE DISTRIBUTIONS:
  -------------------------------------------------------------
  Same Person:          Mean = {pos_scores.mean():.4f}  Std = {pos_scores.std():.4f}
  Different Person:     Mean = {neg_scores.mean():.4f}  Std = {neg_scores.std():.4f}
  Separation Margin:    {pos_scores.mean() - neg_scores.mean():.4f}
{retrieval_block}
{'='*65}
"""
    print(report)

    # Save report
    report_path = PROJECT_ROOT / "evaluation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  [✓] Report: {report_path}")

    # Save scores
    scores_path = PROJECT_ROOT / "evaluation_scores.pkl"
    with open(scores_path, "wb") as f:
        pickle.dump({
            "y_true": y_true, "y_scores": y_scores,
            "threshold": threshold, "auc": auc_val,
            "train_acc": train_acc,
        }, f)

    # Save ROC data
    fpr_arr, tpr_arr, _ = roc_curve(y_true, y_scores)
    roc_path = PROJECT_ROOT / "roc_data.pkl"
    with open(roc_path, "wb") as f:
        pickle.dump({"fpr": fpr_arr, "tpr": tpr_arr, "auc": auc_val}, f)

    # Plots
    _plot_roc(fpr_arr, tpr_arr, auc_val, str(PROJECT_ROOT / "roc_curve.png"))
    _plot_distributions(pos_scores, neg_scores, threshold,
                        str(PROJECT_ROOT / "similarity_distribution.png"))
    _plot_confusion_matrix(cm, str(PROJECT_ROOT / "confusion_matrix.png"))
    print("  [✓] Plots saved: roc_curve.png, similarity_distribution.png, confusion_matrix.png")

    # Update config threshold
    print(f"\n  → Recommended threshold for production: {threshold:.3f}")
    print("  DONE ✓\n")

    return threshold


if __name__ == "__main__":
    evaluate()
