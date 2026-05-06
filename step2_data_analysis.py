"""
step2_data_analysis.py
-----------------------
Analyzes both datasets:
  - Eye dataset: class distribution, sample images
  - Face/Age dataset: age distribution, sample images
  - Image size analysis

Run:
    python step2_data_analysis.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import pandas as pd
from pathlib import Path
from collections import Counter
import config

os.makedirs("models", exist_ok=True)


def analyze_eye_dataset():
    """Analyze Open/Closed eye image dataset."""
    eye_dir = Path("data/raw/eyes")

    if not eye_dir.exists():
        print("[ERROR] Eye dataset not found. Run step1_download_dataset.py first.")
        return None

    class_info = {}
    for folder in sorted(eye_dir.iterdir()):
        if not folder.is_dir():
            continue
        images = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
        if images:
            class_info[folder.name] = images

    if not class_info:
        # Try searching subdirectories
        for sub in eye_dir.rglob("*"):
            if sub.is_dir():
                images = list(sub.glob("*.jpg")) + list(sub.glob("*.png"))
                if images:
                    class_info[sub.name] = images

    total = sum(len(v) for v in class_info.values())
    print(f"\n── Eye Dataset ─────────────────────────────────────")
    print(f"  Total images : {total}")
    for cls, imgs in class_info.items():
        print(f"  {cls:15s}  {len(imgs)} images")
    print(f"────────────────────────────────────────────────────")

    # Bar chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    cls_names = list(class_info.keys())
    cls_counts = [len(v) for v in class_info.values()]
    colors = ["#e05555" if "close" in c.lower() or "closed" in c.lower()
              else "#55a87a" for c in cls_names]

    axes[0].bar(cls_names, cls_counts, color=colors, edgecolor="#444", linewidth=0.7)
    axes[0].set_title("Eye Dataset — Class Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Images")
    for i, (c, v) in enumerate(zip(cls_names, cls_counts)):
        axes[0].text(i, v + 100, str(v), ha="center", fontsize=9)

    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color="#e05555", label="Closed (Drowsy)"),
                             Patch(color="#55a87a", label="Open (Awake)")])

    # Sample images
    sample_images = []
    sample_labels = []
    for cls, imgs in class_info.items():
        for img_path in np.random.choice(imgs, min(4, len(imgs)), replace=False):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                sample_images.append(img)
                sample_labels.append(cls)

    n = min(8, len(sample_images))
    for i in range(n):
        ax = axes[1] if n == 1 else plt.subplot(2, 8, i + 1) if i == 0 else None

    fig2, axes2 = plt.subplots(2, 4, figsize=(12, 5))
    fig2.suptitle("Sample Eye Images", fontweight="bold", fontsize=13)
    for i, ax in enumerate(axes2.flat):
        if i < len(sample_images):
            ax.imshow(sample_images[i], cmap="gray")
            is_closed = "close" in sample_labels[i].lower()
            ax.set_title(sample_labels[i], fontsize=9,
                         color="#cc3333" if is_closed else "#336633",
                         fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("models/eye_sample_images.png", dpi=130)
    plt.show()

    axes[0].figure.savefig("models/eye_class_distribution.png", dpi=130, bbox_inches="tight")
    plt.close("all")

    print("[✓] Saved → models/eye_class_distribution.png")
    print("[✓] Saved → models/eye_sample_images.png")
    return class_info


def analyze_age_dataset():
    """Analyze UTKFace dataset — age from filename."""
    face_dir = Path("data/raw/faces")

    if not face_dir.exists():
        print("[ERROR] Face dataset not found. Run step1_download_dataset.py first.")
        return

    # UTKFace filename: <age>_<gender>_<race>_<timestamp>.jpg
    images = list(face_dir.glob("**/*.jpg")) + list(face_dir.glob("**/*.png"))
    ages   = []

    for img_path in images:
        try:
            age = int(img_path.name.split("_")[0])
            if 0 <= age <= 120:
                ages.append(age)
        except (ValueError, IndexError):
            continue

    print(f"\n── Age Dataset ─────────────────────────────────────")
    print(f"  Total faces  : {len(images)}")
    print(f"  Valid ages   : {len(ages)}")
    print(f"  Age range    : {min(ages)} – {max(ages)}")
    print(f"  Mean age     : {np.mean(ages):.1f}")
    print(f"────────────────────────────────────────────────────")

    # Age distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].hist(ages, bins=30, color="#5588cc", edgecolor="white", linewidth=0.5)
    axes[0].set_title("Age Distribution (UTKFace)", fontweight="bold")
    axes[0].set_xlabel("Age")
    axes[0].set_ylabel("Count")

    # Age group distribution
    bins   = config.AGE_BINS
    labels = config.AGE_LABELS
    counts = [sum(1 for a in ages if bins[i] <= a < bins[i+1])
              for i in range(len(labels))]

    axes[1].barh(labels, counts, color="#7788dd", edgecolor="#444", linewidth=0.5)
    axes[1].set_title("Age Group Distribution", fontweight="bold")
    axes[1].set_xlabel("Count")

    plt.suptitle("UTKFace Dataset Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("models/age_distribution.png", dpi=130)
    plt.show()
    plt.close()
    print("[✓] Saved → models/age_distribution.png")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 2 — DATA LOADING & INITIAL ANALYSIS")
    print("=" * 55)

    analyze_eye_dataset()
    analyze_age_dataset()

    print("\n[✓] Analysis complete! Now run: python step3_preprocess.py")
