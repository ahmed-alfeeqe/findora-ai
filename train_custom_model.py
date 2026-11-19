"""
Findora AI - Train Pair Verification Classifier (Official Benchmark Splits)
============================================================================
Trains a pair verification classifier using the official LFW benchmark splits
(pairsDevTrain.txt for training and pairsDevTest.txt for evaluation).
Uses portable paths from config.py.
"""

import os
import sys
import time
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config import (
    PROJECT_ROOT, LFW_PATH, PAIRS_DEV_TRAIN, PAIRS_DEV_TEST,
    EMBEDDINGS_CACHE_FILE, MODEL_WEIGHTS_FILE
)
from face_processing import extract_embedding

EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PLOT_SAVE_PATH = PROJECT_ROOT / "training_loss_accuracy_curve.png"


def parse_pairs_file(pairs_path):
    positive_pairs = []
    negative_pairs = []

    with open(pairs_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    first_line_parts = lines[0].split("\t")
    n_pairs = int(first_line_parts[0])

    pos_lines = lines[1: 1 + n_pairs]
    for line in pos_lines:
        parts = line.split("\t")
        if len(parts) == 3:
            name, n1, n2 = parts
            p1 = LFW_PATH / name / f"{name}_{int(n1):04d}.jpg"
            p2 = LFW_PATH / name / f"{name}_{int(n2):04d}.jpg"
            positive_pairs.append((str(p1), str(p2)))

    neg_lines = lines[1 + n_pairs:]
    for line in neg_lines:
        parts = line.split("\t")
        if len(parts) == 4:
            name1, n1, name2, n2 = parts
            p1 = LFW_PATH / name1 / f"{name1}_{int(n1):04d}.jpg"
            p2 = LFW_PATH / name2 / f"{name2}_{int(n2):04d}.jpg"
            negative_pairs.append((str(p1), str(p2)))

    return positive_pairs, negative_pairs


def build_feature_vector(emb1, emb2):
    diff = np.abs(emb1 - emb2)
    prod = emb1 * emb2
    cosine = np.array([np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-10)], dtype=np.float32)
    return np.concatenate([diff, prod, cosine])


class FacePairDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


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


def main():
    print("=" * 65)
    print("  Findora AI - Train Pair Verification Classifier")
    print("=" * 65)

    if not PAIRS_DEV_TRAIN.is_file() or not PAIRS_DEV_TEST.is_file():
        print(f"Error: pairs files not found in {PAIRS_DEV_TRAIN.parent}")
        return

    train_pos, train_neg = parse_pairs_file(PAIRS_DEV_TRAIN)
    test_pos, test_neg = parse_pairs_file(PAIRS_DEV_TEST)

    print(f"  Train: {len(train_pos)} pos + {len(train_neg)} neg = {len(train_pos)+len(train_neg)} pairs")
    print(f"  Test:  {len(test_pos)} pos + {len(test_neg)} neg = {len(test_pos)+len(test_neg)} pairs")

    cache = {}
    if EMBEDDINGS_CACHE_FILE.is_file():
        with open(EMBEDDINGS_CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        print(f"  Loaded {len(cache)} cached embeddings.")

    def prepare_dataset(pairs, labels):
        X, y = [], []
        for (p1, p2), label in zip(pairs, labels):
            e1, e2 = cache.get(p1), cache.get(p2)
            if e1 is not None and e2 is not None:
                X.append(build_feature_vector(e1, e2))
                y.append(label)
        return np.array(X), np.array(y)

    X_train, y_train = prepare_dataset(train_pos + train_neg, [1]*len(train_pos) + [0]*len(train_neg))
    X_test, y_test = prepare_dataset(test_pos + test_neg, [1]*len(test_pos) + [0]*len(test_neg))

    print(f"  Prepared {len(X_train)} training samples and {len(X_test)} testing samples.")

    train_loader = DataLoader(FacePairDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(FacePairDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = FindoraMatchingClassifier(1025)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"\n{'Epoch':<10} | {'Train Loss':<12} | {'Train Acc':<12} | {'Val Loss':<12} | {'Val Acc':<12}")
    print("-" * 65)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t_loss, t_corr, t_tot = 0.0, 0, 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            t_loss += loss.item() * len(by)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            t_corr += (preds == by).sum().item()
            t_tot += len(by)

        train_loss = t_loss / t_tot
        train_acc = t_corr / t_tot

        model.eval()
        v_loss, v_corr, v_tot = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in test_loader:
                logits = model(bx)
                loss = criterion(logits, by)
                v_loss += loss.item() * len(by)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                v_corr += (preds == by).sum().item()
                v_tot += len(by)

        val_loss = v_loss / v_tot
        val_acc = v_corr / v_tot

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] | {train_loss:<12.4f} | {train_acc*100:<11.2f}% | {val_loss:<12.4f} | {val_acc*100:<11.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), str(MODEL_WEIGHTS_FILE))

    print("-" * 65)
    print(f"  [✓] Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"  [✓] Weights saved to: {MODEL_WEIGHTS_FILE}")

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(range(1, EPOCHS + 1), history["train_loss"], 'b-o', label='Train Loss')
    ax1.plot(range(1, EPOCHS + 1), history["val_loss"], 'r-s', label='Val Loss')
    ax1.set_title('Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["train_acc"]], 'b-o', label='Train Acc')
    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["val_acc"]], 'g-s', label='Val Acc')
    ax2.set_title('Accuracy Curves')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(str(PLOT_SAVE_PATH), dpi=150)
    plt.close()
    print(f"  [✓] Curves saved to: {PLOT_SAVE_PATH}")


if __name__ == "__main__":
    main()
