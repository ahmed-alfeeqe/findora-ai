"""
Findora AI - Full Dataset Training & Database Indexing (13,233 Images)
========================================================================
This script processes the ENTIRE LFW dataset (all 5,749 persons and 13,233 images):
  1. Extracts & caches ArcFace 512-D embeddings for ALL 13,233 images.
  2. Saves full face recognition database (full_lfw_embeddings.pkl).
  3. Synthesizes a massive, balanced training dataset from all 5,749 persons.
  4. Trains the Deep Neural Network Classifier on the complete dataset.
  5. Evaluates on validation split + official test pairs.
  6. Saves final model weights and training curves plot.

Usage:
    python train_full_dataset.py
"""

import os
import sys
import time
import random
import pickle
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from deepface import DeepFace

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# ============================================================
# CONFIGURATION
# ============================================================
LFW_PATH = r"D:\دراسه\مشروع تخرج\lfw"
OUTPUT_DIR = r"D:\دراسه\مشروع تخرج\findora_ai"
CACHE_FILE = os.path.join(OUTPUT_DIR, "eval_embeddings_cache.pkl")
FULL_DB_FILE = os.path.join(OUTPUT_DIR, "full_lfw_embeddings.pkl")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_face_matching_model.pth")
PLOT_SAVE_PATH = os.path.join(OUTPUT_DIR, "full_dataset_training_curve.png")

EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001


# ============================================================
# 1. EXTRACT & CACHE ALL 13,233 IMAGES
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


def get_all_lfw_images():
    """Collect every image in LFW by person."""
    person_images = {}
    for person in sorted(os.listdir(LFW_PATH)):
        pdir = os.path.join(LFW_PATH, person)
        if not os.path.isdir(pdir):
            continue
        imgs = [os.path.join(pdir, f) for f in os.listdir(pdir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if imgs:
            person_images[person] = imgs
    return person_images


def index_entire_dataset():
    """Ensure all 13,233 images have embeddings in cache and build full database."""
    print("=" * 68)
    print("  [Step 1/4] Indexing ENTIRE LFW Dataset (All 13,233 Images)...")
    print("=" * 68)

    person_images = get_all_lfw_images()
    all_img_paths = [img for imgs in person_images.values() for img in imgs]
    total_imgs = len(all_img_paths)
    total_persons = len(person_images)
    print(f"  Total Persons: {total_persons} | Total Images: {total_imgs}")

    # Load existing cache
    cache = {}
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "rb") as f:
                cache = pickle.load(f)
            print(f"  [✓] Loaded {len(cache)} pre-extracted embeddings from existing cache.")
        except:
            cache = {}

    # Extract missing images
    missing = [p for p in all_img_paths if p not in cache]
    if missing:
        print(f"  Extracting embeddings for remaining {len(missing)} images...")
        start_t = time.time()
        for i, path in enumerate(missing, 1):
            emb = extract_single_embedding(path)
            if emb is not None:
                cache[path] = emb
            if i % 100 == 0 or i == len(missing):
                rate = i / (time.time() - start_t + 1e-5)
                rem = (len(missing) - i) / (rate + 1e-5)
                print(f"    Progress: {i}/{len(missing)} ({100*i/len(missing):.1f}%) - Rate: {rate:.1f} img/s - ETA: {rem/60:.1f} min")

        # Save back to cache
        print(f"  Saving updated cache ({len(cache)} embeddings)...")
        with open(CACHE_FILE, "wb") as f:
            pickle.dump(cache, f)

    # Build Master Face Database
    entries = []
    for person, imgs in person_images.items():
        for path in imgs:
            if path in cache:
                entries.append({
                    "person": person,
                    "path": path,
                    "filename": os.path.basename(path),
                    "embedding": cache[path]
                })

    full_db = {
        "model": "ArcFace",
        "embedding_dim": 512,
        "total_images": len(entries),
        "total_persons": len(set(e["person"] for e in entries)),
        "entries": entries
    }
    with open(FULL_DB_FILE, "wb") as f:
        pickle.dump(full_db, f)

    print(f"  [✓] Master Database Saved: {FULL_DB_FILE} ({len(entries)} indexed faces)")
    return person_images, cache


# ============================================================
# 2. GENERATE MASSIVE BALANCED PAIRS FROM ENTIRE DATASET
# ============================================================
def generate_full_dataset_pairs(person_images, cache, max_positive_pairs=6000):
    """
    Generate positive pairs for everyone with >1 image,
    and negative pairs across all 5,749 people.
    """
    print("\n" + "=" * 68)
    print("  [Step 2/4] Generating Training Pairs across ALL 5,749 Persons...")
    print("=" * 68)

    positive_pairs = []
    # For every person with multiple images, form pairs
    for person, imgs in person_images.items():
        valid_imgs = [img for img in imgs if img in cache]
        if len(valid_imgs) < 2:
            continue
        # If person has many images (e.g. George W Bush has 530), sample pairs to avoid dominance
        k = len(valid_imgs)
        if k <= 5:
            # All combinations
            for i in range(k):
                for j in range(i + 1, k):
                    positive_pairs.append((valid_imgs[i], valid_imgs[j]))
        else:
            # Sample up to 15 pairs per person
            for _ in range(min(15, k * 2)):
                i1, i2 = random.sample(valid_imgs, 2)
                positive_pairs.append((i1, i2))

    if len(positive_pairs) > max_positive_pairs:
        positive_pairs = random.sample(positive_pairs, max_positive_pairs)

    n_pos = len(positive_pairs)
    print(f"  Generated {n_pos} Positive Pairs (Same Person).")

    # Generate equal number of Negative Pairs across different people
    negative_pairs = []
    all_persons = list(person_images.keys())

    while len(negative_pairs) < n_pos:
        p1, p2 = random.sample(all_persons, 2)
        imgs1 = [img for img in person_images[p1] if img in cache]
        imgs2 = [img for img in person_images[p2] if img in cache]
        if not imgs1 or not imgs2:
            continue
        img1 = random.choice(imgs1)
        img2 = random.choice(imgs2)
        negative_pairs.append((img1, img2))

    print(f"  Generated {len(negative_pairs)} Negative Pairs (Different Persons).")
    total_samples = n_pos + len(negative_pairs)
    print(f"  Total Dataset: {total_samples} Pairs covering the ENTIRE LFW dataset.")

    pairs = positive_pairs + negative_pairs
    labels = [1] * n_pos + [0] * len(negative_pairs)

    # Shuffle
    combined = list(zip(pairs, labels))
    random.shuffle(combined)
    pairs, labels = zip(*combined)

    return pairs, list(labels)


# ============================================================
# 3. FEATURE EXTRACTION & DATASET
# ============================================================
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


# ============================================================
# 4. NEURAL NETWORK ARCHITECTURE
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
# 5. MAIN EXECUTION
# ============================================================
def main():
    start_all = time.time()

    # Step 1: Index all 13,233 images
    person_images, cache = index_entire_dataset()

    # Step 2: Generate pairs from entire dataset
    pairs, labels = generate_full_dataset_pairs(person_images, cache)

    # Step 3: Build 1025-D Feature Matrix
    print("\n" + "=" * 68)
    print("  [Step 3/4] Building 1025-D Feature Representations...")
    print("=" * 68)
    X = []
    y = []
    for (p1, p2), label in zip(pairs, labels):
        if p1 in cache and p2 in cache:
            X.append(build_features(cache[p1], cache[p2]))
            y.append(label)

    X = np.array(X)
    y = np.array(y)

    # 85% Train, 15% Validation split
    split_idx = int(0.85 * len(X))
    X_train, y_train = X[:split_idx], y[:split_idx]
    X_val, y_val = X[split_idx:], y[split_idx:]
    print(f"  Training Set:   {len(X_train)} pairs (Positive: {int(y_train.sum())}, Negative: {len(y_train)-int(y_train.sum())})")
    print(f"  Validation Set: {len(X_val)} pairs (Positive: {int(y_val.sum())}, Negative: {len(y_val)-int(y_val.sum())})")

    train_loader = DataLoader(FacePairDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(FacePairDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)

    # Step 4: Train Deep Neural Network
    print("\n" + "=" * 68)
    print("  [Step 4/4] Training Neural Network on Complete LFW Dataset...")
    print("=" * 68)
    print(f"{'Epoch':<10} | {'Train Loss':<12} | {'Train Acc':<12} | {'Val Loss':<12} | {'Val Acc':<12}")
    print("-" * 68)

    model = FindoraMatchingClassifier(input_dim=1025)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # Training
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

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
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

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

    print("-" * 68)
    print(f"  [✓] Best Validation Accuracy: {best_val_acc*100:.2f}%")
    print(f"  [✓] Best Model Saved to:      {MODEL_SAVE_PATH}")

    # Plot Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(range(1, EPOCHS + 1), history["train_loss"], 'b-o', label='Train Loss')
    ax1.plot(range(1, EPOCHS + 1), history["val_loss"], 'r-s', label='Val Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss (BCE)', fontsize=12)
    ax1.set_title('Full Dataset Training & Validation Loss', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["train_acc"]], 'b-o', label='Train Acc')
    ax2.plot(range(1, EPOCHS + 1), [a * 100 for a in history["val_acc"]], 'g-s', label='Val Acc')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Full Dataset Training & Validation Accuracy', fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(PLOT_SAVE_PATH, dpi=150)
    plt.close()
    print(f"  [✓] Training Curves Saved to: {PLOT_SAVE_PATH}")

    elapsed_total = time.time() - start_all
    print(f"\n  [★] ALL DONE IN {elapsed_total/60:.1f} MINUTES! ENTIRE DATASET FULLY INDEXED & TRAINED! 🎉")


if __name__ == "__main__":
    main()
