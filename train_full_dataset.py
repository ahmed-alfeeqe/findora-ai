"""
Findora AI - Full Dataset Training & Database Indexing (13,233 Images)
========================================================================
Processes the LFW dataset:
  1. Ensures full face recognition database (findora_embeddings.pkl) using config.py.
  2. Synthesizes a balanced training dataset across identities.
  3. Trains the Neural Network Classifier.
  4. Saves model weights and training curves plot.
"""

import os
import sys
import time
import random
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from config import (
    PROJECT_ROOT, LFW_PATH, EMBEDDINGS_CACHE_FILE,
    EMBEDDINGS_DB_FILE, MODEL_WEIGHTS_FILE, MODEL_NAME, DETECTOR_BACKEND
)
from face_processing import extract_embedding

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001
PLOT_SAVE_PATH = PROJECT_ROOT / "full_dataset_training_curve.png"


def get_all_lfw_images():
    person_images = {}
    for person_dir in sorted(LFW_PATH.iterdir()):
        if not person_dir.is_dir():
            continue
        imgs = [str(f) for f in sorted(person_dir.iterdir()) if f.suffix.lower() in ('.jpg', '.jpeg', '.png')]
        if imgs:
            person_images[person_dir.name] = imgs
    return person_images


def generate_pairs(person_images, cache, max_positive_pairs=6000):
    positive_pairs = []
    for person, imgs in person_images.items():
        valid_imgs = [img for img in imgs if img in cache]
        if len(valid_imgs) < 2:
            continue
        k = len(valid_imgs)
        if k <= 5:
            for i in range(k):
                for j in range(i + 1, k):
                    positive_pairs.append((valid_imgs[i], valid_imgs[j]))
        else:
            for _ in range(min(15, k * 2)):
                i1, i2 = random.sample(valid_imgs, 2)
                positive_pairs.append((i1, i2))

    if len(positive_pairs) > max_positive_pairs:
        positive_pairs = random.sample(positive_pairs, max_positive_pairs)

    n_pos = len(positive_pairs)
    negative_pairs = []
    all_persons = list(person_images.keys())

    while len(negative_pairs) < n_pos:
        p1, p2 = random.sample(all_persons, 2)
        imgs1 = [img for img in person_images[p1] if img in cache]
        imgs2 = [img for img in person_images[p2] if img in cache]
        if not imgs1 or not imgs2:
            continue
        negative_pairs.append((random.choice(imgs1), random.choice(imgs2)))

    pairs = positive_pairs + negative_pairs
    labels = [1] * n_pos + [0] * len(negative_pairs)

    combined = list(zip(pairs, labels))
    random.shuffle(combined)
    pairs, labels = zip(*combined)
    return pairs, list(labels)


def build_features(emb1, emb2):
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
    print("  Findora AI - Full Dataset Pair Classifier Training")
    print("=" * 65)

    person_images = get_all_lfw_images()
    cache = {}
    if EMBEDDINGS_CACHE_FILE.is_file():
        with open(EMBEDDINGS_CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        print(f"  Loaded {len(cache)} pre-extracted embeddings from cache.")

    pairs, labels = generate_pairs(person_images, cache)
    print(f"  Generated {len(pairs)} balanced training pairs.")

    X, y = [], []
    for (p1, p2), label in zip(pairs, labels):
        if p1 in cache and p2 in cache:
            X.append(build_features(cache[p1], cache[p2]))
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    split_idx = int(0.85 * len(X))
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]

    train_loader = DataLoader(FacePairDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(FacePairDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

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
            for bx, by in val_loader:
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
    ax1.set_title('Full Dataset Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["train_acc"]], 'b-o', label='Train Acc')
    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["val_acc"]], 'g-s', label='Val Acc')
    ax2.set_title('Full Dataset Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(str(PLOT_SAVE_PATH), dpi=150)
    plt.close()
    print(f"  [✓] Plots saved to: {PLOT_SAVE_PATH}")


if __name__ == "__main__":
    main()
