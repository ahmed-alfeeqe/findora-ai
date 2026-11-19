"""
Findora AI - Visual Results Plotter
====================================
Generates visual plots from evaluation outputs:
  - ROC Curve (roc_curve.png)
  - Confusion Matrix (confusion_matrix.png)
  - Similarity Distribution (similarity_distribution.png)
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from config import PROJECT_ROOT

OUTPUT_DIR = PROJECT_ROOT


def plot_roc_curve():
    """Plot ROC Curve."""
    roc_path = OUTPUT_DIR / "roc_data.pkl"
    if not roc_path.is_file():
        print(f"Skipping ROC curve: {roc_path} not found.")
        return

    with open(roc_path, "rb") as f:
        data = pickle.load(f)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(data["fpr"], data["tpr"], 'b-', linewidth=2,
            label=f'ArcFace (AUC = {data["auc"]:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Findora AI - ROC Curve (LFW Dataset)', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    save_path = OUTPUT_DIR / "roc_curve.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [✓] ROC Curve saved to: {save_path}")


def plot_confusion_matrix_chart():
    """Plot Confusion Matrix."""
    scores_path = OUTPUT_DIR / "evaluation_scores.pkl"
    if not scores_path.is_file():
        print(f"Skipping Confusion Matrix: {scores_path} not found.")
        return

    with open(scores_path, "rb") as f:
        data = pickle.load(f)

    y_true = data["y_true"]
    y_scores = data["y_scores"]
    threshold = data["threshold"]
    y_pred = (y_scores >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Different", "Same"]
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f'Findora AI - Confusion Matrix\n(Threshold = {threshold:.3f})', fontsize=13)

    save_path = OUTPUT_DIR / "confusion_matrix.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [✓] Confusion Matrix saved to: {save_path}")


def plot_similarity_distributions():
    """Plot distribution of similarities for positive and negative pairs."""
    scores_path = OUTPUT_DIR / "evaluation_scores.pkl"
    if not scores_path.is_file():
        print(f"Skipping Similarity Distribution: {scores_path} not found.")
        return

    with open(scores_path, "rb") as f:
        data = pickle.load(f)

    y_true = data["y_true"]
    y_scores = data["y_scores"]
    threshold = data["threshold"]

    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(neg_scores, bins=50, alpha=0.6, color='red', label='Different Persons (Negative)', density=True)
    ax.hist(pos_scores, bins=50, alpha=0.6, color='green', label='Same Person (Positive)', density=True)
    ax.axvline(x=threshold, color='black', linestyle='--', linewidth=2,
               label=f'Optimal Threshold ({threshold:.3f})')

    ax.set_xlabel('Cosine Similarity Score', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Findora AI - Similarity Score Distribution', fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    save_path = OUTPUT_DIR / "similarity_distribution.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [✓] Distribution plot saved to: {save_path}")


def main():
    print("=" * 60)
    print("  Findora AI - Generating Evaluation Plots")
    print("=" * 60)
    plot_roc_curve()
    plot_confusion_matrix_chart()
    plot_similarity_distributions()
    print("  All plots generated successfully! ✓")


if __name__ == "__main__":
    main()
