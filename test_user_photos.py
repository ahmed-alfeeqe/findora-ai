"""
Findora AI - Test Verification with Real User Photos
=====================================================
Uses the production Findora Face Matcher engine to test
custom user photos in user_test/.
"""

import os
import sys
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from config import PROJECT_ROOT, LFW_PATH, DEFAULT_SIMILARITY_THRESHOLD
from face_matcher import FindoraFaceMatcher

USER_DIR = PROJECT_ROOT / "user_test"
RESULT_PLOT = PROJECT_ROOT / "user_test_results.png"


def test_user_photos():
    print("=" * 65)
    print("  Findora AI - Testing Real User Photos")
    print("=" * 65)

    if not USER_DIR.is_dir():
        print(f"Directory {USER_DIR} not found. Skipping user photos test.")
        return

    matcher = FindoraFaceMatcher()

    train_photo = USER_DIR / "photo_1_train.jpg"
    test_photos = [
        USER_DIR / "photo_2_test.jpg",
        USER_DIR / "photo_3_test.jpg",
        USER_DIR / "photo_4_test.jpg",
        USER_DIR / "photo_5_test.jpg"
    ]

    if not train_photo.is_file():
        print(f"Reference photo {train_photo} not found.")
        return

    print(f"\n  [Reference Photo]: {train_photo.name}")
    print(f"  Operating Threshold: {matcher.threshold:.3f}\n")

    results = []
    for test_p in test_photos:
        if not test_p.is_file():
            continue
        t0 = time.time()
        res = matcher.verify(str(train_photo), str(test_p))
        elapsed = time.time() - t0

        if "error" in res:
            print(f"  [X] Error on {test_p.name}: {res['error']}")
            continue

        is_match = res["same_person"]
        sim = res["similarity_score"]
        status = "MATCH ✓" if is_match else "NO MATCH ✗"

        print(f"  vs {test_p.name:<20s} | Similarity: {sim:.4f} | {status} ({elapsed:.3f}s)")
        results.append((test_p, sim, is_match))

    # Plot
    if results:
        n_tests = len(results)
        fig, axes = plt.subplots(1, n_tests + 1, figsize=(3.5 * (n_tests + 1), 4.5))

        axes[0].imshow(Image.open(train_photo))
        axes[0].set_title(f"Reference Photo\n{train_photo.name}", fontsize=10, fontweight='bold')
        axes[0].axis('off')

        for i, (path, sim, is_m) in enumerate(results, 1):
            color = 'green' if is_m else 'red'
            status = 'MATCH ✓' if is_m else 'NO MATCH ✗'
            axes[i].imshow(Image.open(path))
            axes[i].set_title(f"{path.name}\nSim: {sim:.4f}\n{status}", fontsize=10, color=color, fontweight='bold')
            axes[i].axis('off')

        fig.suptitle("Findora AI - User Photos Verification Test", fontsize=13, fontweight='bold')
        plt.tight_layout()
        fig.savefig(RESULT_PLOT, dpi=130)
        plt.close()
        print(f"\n  [✓] Visual test results saved to: {RESULT_PLOT}")


if __name__ == "__main__":
    test_user_photos()
