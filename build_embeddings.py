"""
Findora AI - Face Embeddings Builder
=====================================
This script processes the entire LFW dataset using DeepFace (ArcFace model),
extracts face embeddings for every image, and saves them to a pickle file
for fast matching later.

Usage:
    python build_embeddings.py

Output:
    - findora_embeddings.pkl  (all embeddings + metadata)
    - build_report.txt        (summary report)
"""

import os
import sys
import time
import pickle
import numpy as np
from tqdm import tqdm
from deepface import DeepFace

# ============================================================
# CONFIGURATION
# ============================================================
LFW_PATH = r"D:\دراسه\مشروع تخرج\lfw"
OUTPUT_DIR = r"D:\دراسه\مشروع تخرج\findora_ai"
MODEL_NAME = "ArcFace"          # Best accuracy model
DETECTOR_BACKEND = "opencv"     # Fast and reliable
EMBEDDING_FILE = os.path.join(OUTPUT_DIR, "findora_embeddings.pkl")
REPORT_FILE = os.path.join(OUTPUT_DIR, "build_report.txt")


def collect_images(lfw_path):
    """Collect all image paths and their person labels from LFW dataset."""
    images = []
    for person_name in sorted(os.listdir(lfw_path)):
        person_dir = os.path.join(lfw_path, person_name)
        if not os.path.isdir(person_dir):
            continue
        for img_file in sorted(os.listdir(person_dir)):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                images.append({
                    "path": os.path.join(person_dir, img_file),
                    "person_name": person_name,
                    "filename": img_file
                })
    return images


def extract_embedding(img_path, model_name, detector_backend):
    """Extract face embedding from a single image."""
    try:
        result = DeepFace.represent(
            img_path=img_path,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=False,    # Don't crash if no face detected
            align=True
        )
        if result and len(result) > 0:
            return np.array(result[0]["embedding"], dtype=np.float32)
    except Exception as e:
        return None
    return None


def build_embeddings():
    """Main function to build embeddings for entire LFW dataset."""
    print("=" * 60)
    print("  Findora AI - Building Face Embeddings Database")
    print("=" * 60)
    print(f"  Model:    {MODEL_NAME}")
    print(f"  Detector: {DETECTOR_BACKEND}")
    print(f"  Dataset:  {LFW_PATH}")
    print("=" * 60)

    # Step 1: Collect all images
    print("\n[1/3] Collecting images...")
    images = collect_images(LFW_PATH)
    total_images = len(images)
    unique_persons = len(set(img["person_name"] for img in images))
    print(f"  Found {total_images} images of {unique_persons} persons")

    # Step 2: Warm up the model (first call downloads weights)
    print(f"\n[2/3] Loading {MODEL_NAME} model (first time may download weights)...")
    test_img = images[0]["path"]
    _ = extract_embedding(test_img, MODEL_NAME, DETECTOR_BACKEND)
    print("  Model loaded successfully!")

    # Step 3: Extract embeddings for all images
    print(f"\n[3/3] Extracting embeddings for {total_images} images...")
    start_time = time.time()

    embeddings_db = {
        "model": MODEL_NAME,
        "detector": DETECTOR_BACKEND,
        "entries": [],
        "embedding_dim": None
    }

    success_count = 0
    fail_count = 0
    failed_images = []

    for img_info in tqdm(images, desc="Processing", unit="img"):
        embedding = extract_embedding(img_info["path"], MODEL_NAME, DETECTOR_BACKEND)

        if embedding is not None:
            entry = {
                "person_name": img_info["person_name"],
                "filename": img_info["filename"],
                "path": img_info["path"],
                "embedding": embedding
            }
            embeddings_db["entries"].append(entry)
            success_count += 1

            if embeddings_db["embedding_dim"] is None:
                embeddings_db["embedding_dim"] = len(embedding)
        else:
            fail_count += 1
            failed_images.append(img_info["path"])

    elapsed = time.time() - start_time

    # Save embeddings
    print(f"\n  Saving embeddings to {EMBEDDING_FILE}...")
    with open(EMBEDDING_FILE, "wb") as f:
        pickle.dump(embeddings_db, f)

    file_size_mb = os.path.getsize(EMBEDDING_FILE) / (1024 * 1024)

    # Generate report
    report = f"""
{'='*60}
  FINDORA AI - BUILD REPORT
{'='*60}

  Model:          {MODEL_NAME}
  Detector:       {DETECTOR_BACKEND}
  Embedding Dim:  {embeddings_db['embedding_dim']}

  Dataset:        {LFW_PATH}
  Total Images:   {total_images}
  Unique Persons: {unique_persons}

  Successfully Processed: {success_count} ({100*success_count/total_images:.1f}%)
  Failed:                 {fail_count} ({100*fail_count/total_images:.1f}%)

  Total Time:     {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)
  Avg per Image:  {elapsed/total_images:.2f} seconds
  
  Output File:    {EMBEDDING_FILE}
  File Size:      {file_size_mb:.1f} MB

{'='*60}
"""

    print(report)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)
        if failed_images:
            f.write("\nFailed Images:\n")
            for fp in failed_images:
                f.write(f"  - {fp}\n")

    print(f"  Report saved to {REPORT_FILE}")
    print("  DONE! ✓")


if __name__ == "__main__":
    build_embeddings()
