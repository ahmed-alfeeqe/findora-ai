"""
Findora AI - Custom Neural Network Training
=============================================
This script trains a Deep Learning Face Matching Network on top of
ArcFace 512-D embeddings using PyTorch.

You can run this directly in VS Code!
It prints:
  - Epoch-by-Epoch Loss & Accuracy
  - Saves the best trained model (best_face_matching_model.pth)
  - Plots Training vs Validation Loss & Accuracy curves

Usage in VS Code:
  Just open this file and click the 'Play' (Run) button or press F5!
"""

import os
import sys
import time
import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from deepface import DeepFace

# ============================================================
# CONFIGURATION
# ============================================================
LFW_PATH = r"D:\دراسه\مشروع تخرج\lfw"
TRAIN_PAIRS_FILE = r"D:\دراسه\مشروع تخرج\pairsDevTrain.txt"
TEST_PAIRS_FILE = r"D:\دراسه\مشروع تخرج\pairsDevTest.txt"
OUTPUT_DIR = r"D:\دراسه\مشروع تخرج\findora_ai"
CACHE_FILE = os.path.join(OUTPUT_DIR, "eval_embeddings_cache.pkl")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_face_matching_model.pth")
PLOT_SAVE_PATH = os.path.join(OUTPUT_DIR, "training_loss_accuracy_curve.png")

EPOCHS = 15
BATCH_SIZE = 64
LEARNING_RATE = 0.001


# ============================================================
# 1. PARSE LFW BENCHMARK PAIRS
# ============================================================
def get_image_path(name, num):
    return os.path.join(LFW_PATH, name, f"{name}_{int(num):04d}.jpg")


def parse_pairs(pairs_path):
    with open(pairs_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    n_pairs = int(lines[0].split("\t")[0])
    pairs = []
    labels = []

    # Positive pairs (Same person -> 1)
    for line in lines[1 : 1 + n_pairs]:
        parts = line.split("\t")
        if len(parts) == 3:
            pairs.append((get_image_path(parts[0], parts[1]), get_image_path(parts[0], parts[2])))
            labels.append(1)

    # Negative pairs (Different persons -> 0)
    for line in lines[1 + n_pairs :]:
        parts = line.split("\t")
        if len(parts) == 4:
            pairs.append((get_image_path(parts[0], parts[1]), get_image_path(parts[2], parts[3])))
            labels.append(0)

    return pairs, labels


# ============================================================
# 2. FEATURE EXTRACTION & DATASET
# ============================================================
def extract_single_embedding(img_path):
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
    except:
        pass
    return None


def build_pair_features(emb1, emb2):
    """
    Combine embeddings into a rich similarity feature vector:
      - Absolute difference: |emb1 - emb2| (512-D)
      - Element-wise product: emb1 * emb2 (512-D)
      - Cosine similarity: (1-D)
    Total feature size = 1025-D
    """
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


# ============================================================
# 3. NEURAL NETWORK ARCHITECTURE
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

            nn.Linear(64, 1)  # Logits for Binary Cross Entropy
        )

    def forward(self, x):
        return self.network(x)


# ============================================================
# 4. MAIN TRAINING & EVALUATION PIPELINE
# ============================================================
def train_model():
    print("=" * 65)
    print("  Findora AI - Training Custom Face Matching Neural Network")
    print("=" * 65)

    # Load cache
    cache = {}
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "rb") as f:
            cache = pickle.load(f)
        print(f"[✓] Loaded {len(cache)} pre-extracted embeddings from cache.")

    # 1. Parse Train & Test pairs
    print("\n[1/4] Loading training & testing pairs...")
    train_pairs, train_labels = parse_pairs(TRAIN_PAIRS_FILE)
    test_pairs, test_labels = parse_pairs(TEST_PAIRS_FILE)
    print(f"  Training pairs: {len(train_pairs)} (Pos: {train_labels.count(1)}, Neg: {train_labels.count(0)})")
    print(f"  Testing pairs:  {len(test_pairs)} (Pos: {test_labels.count(1)}, Neg: {test_labels.count(0)})")

    # Extract any missing embeddings for train dataset
    all_imgs = set([p[0] for p in train_pairs] + [p[1] for p in train_pairs])
    missing = [img for img in all_imgs if img not in cache]
    if missing:
        print(f"  Extracting embeddings for {len(missing)} new images in train set...")
        for i, img in enumerate(missing, 1):
            if i % 100 == 0 or i == len(missing):
                print(f"    Progress: {i}/{len(missing)} ({100*i/len(missing):.1f}%)")
            emb = extract_single_embedding(img)
            if emb is not None:
                cache[img] = emb
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)

    # 2. Build feature matrices
    print("\n[2/4] Building feature representations (1025-D vectors)...")
    X_train, y_train = [], []
    for (p1, p2), label in zip(train_pairs, train_labels):
        if p1 in cache and p2 in cache:
            feat = build_pair_features(cache[p1], cache[p2])
            X_train.append(feat)
            y_train.append(label)

    X_test, y_test = [], []
    for (p1, p2), label in zip(test_pairs, test_labels):
        if p1 in cache and p2 in cache:
            feat = build_pair_features(cache[p1], cache[p2])
            X_test.append(feat)
            y_test.append(label)

    X_train, y_train = np.array(X_train), np.array(y_train)
    X_test, y_test = np.array(X_test), np.array(y_test)
    print(f"  Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")

    # Create DataLoaders
    train_dataset = FacePairDataset(X_train, y_train)
    test_dataset = FacePairDataset(X_test, y_test)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 3. Model, Loss, Optimizer
    model = FindoraMatchingClassifier(input_dim=1025)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # 4. Training Loop
    print("\n[3/4] Starting Neural Network Training...")
    print("-" * 65)
    print(f"{'Epoch':<10} | {'Train Loss':<12} | {'Train Acc':<12} | {'Val Loss':<12} | {'Val Acc':<12}")
    print("-" * 65)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # Training Phase
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_batch)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

        train_loss = total_loss / total
        train_acc = correct / total

        # Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * len(y_batch)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                val_correct += (preds == y_batch).sum().item()
                val_total += len(y_batch)

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch:02d}/{EPOCHS:02d}] | {train_loss:<12.4f} | {train_acc*100:<11.2f}% | {val_loss:<12.4f} | {val_acc*100:<11.2f}%")

        # Save Best Model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print("-" * 65)
    print(f"  [✓] Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"  [✓] Model weights saved to:   {MODEL_SAVE_PATH}")

    # 5. Plot Training Curves
    print("\n[4/4] Saving Training Curves Plot...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Curve
    ax1.plot(range(1, EPOCHS + 1), history["train_loss"], 'b-o', label='Train Loss')
    ax1.plot(range(1, EPOCHS + 1), history["val_loss"], 'r-s', label='Val Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (BCE)', fontsize=12)
    ax1.set_title('Training & Validation Loss', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy Curve
    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["train_acc"]], 'b-o', label='Train Acc')
    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["val_acc"]], 'g-s', label='Val Acc')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training & Validation Accuracy', fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(PLOT_SAVE_PATH, dpi=150)
    plt.close()
    print(f"  [✓] Curves plot saved to:    {PLOT_SAVE_PATH}")
    print("\n  TRAINING COMPLETE! READY FOR GRADUATION PROJECT PRESENTATION! 🎉")


if __name__ == "__main__":
    train_model()
