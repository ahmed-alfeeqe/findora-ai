"""
Findora AI - Visualization & Plots
====================================
Generate evaluation plots: ROC Curve, Similarity Distribution,
Confusion Matrix heatmap.

Usage:
    python plot_results.py
"""

import os
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

OUTPUT_DIR = r"D:\دراسه\مشروع تخرج\findora_ai"


def plot_roc_curve():
    """Plot ROC Curve."""
    roc_path = os.path.join(OUTPUT_DIR, "roc_data.pkl")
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

    save_path = os.path.join(OUTPUT_DIR, "roc_curve.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ROC Curve saved to {save_path}")


def plot_similarity_distribution():
    """Plot similarity score distributions for positive and negative pairs."""
    scores_path = os.path.join(OUTPUT_DIR, "evaluation_scores.pkl")
    with open(scores_path, "rb") as f:
        data = pickle.load(f)

    y_true = data["y_true"]
    y_scores = data["y_scores"]
    threshold = data["threshold"]

    pos_scores = y_scores[y_true == 1]
    neg_scores = y_scores[y_true == 0]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(neg_scores, bins=50, alpha=0.6, color='red', label='Different Persons', density=True)
    ax.hist(pos_scores, bins=50, alpha=0.6, color='green', label='Same Person', density=True)
    ax.axvline(x=threshold, color='black', linestyle='--', linewidth=2,
               label=f'Threshold = {threshold:.2f}')
    ax.set_xlabel('Cosine Similarity', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Findora AI - Similarity Score Distribution', fontsize=14)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    save_path = os.path.join(OUTPUT_DIR, "similarity_distribution.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Similarity Distribution saved to {save_path}")


def plot_confusion_matrix():
    """Plot confusion matrix heatmap."""
    scores_path = os.path.join(OUTPUT_DIR, "evaluation_scores.pkl")
    with open(scores_path, "rb") as f:
        data = pickle.load(f)

    y_true = data["y_true"]
    y_pred = (data["y_scores"] >= data["threshold"]).astype(int)

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Different", "Same Person"])
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title('Findora AI - Confusion Matrix', fontsize=14)

    save_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Confusion Matrix saved to {save_path}")


if __name__ == "__main__":
    print("Generating plots...\n")
    plot_roc_curve()
    plot_similarity_distribution()
    plot_confusion_matrix()
    print("\nAll plots generated! ✓")
