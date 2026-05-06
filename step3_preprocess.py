"""
step3_preprocess.py
--------------------
Preprocesses BOTH datasets:

  Drowsiness Dataset:
    - Balances Open/Closed eye images
    - Augments under-represented class
    - Splits into train/val/test
    - Resizes to 24x24 grayscale

  Age Dataset:
    - Bins ages into 7 age groups
    - Balances age groups
    - Splits into train/val/test
    - Resizes to 128x128 RGB

Run:
    python step3_preprocess.py
"""

import os
import shutil
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
import config

random.seed(42)
np.random.seed(42)


# ══════════════════════════════════════════════════════════════════════════════
# EYE DATASET PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def augment_eye(img: np.ndarray) -> list:
    """Augmentations for grayscale eye images."""
    h, w = img.shape[:2]
    aug  = []

    aug.append(cv2.flip(img, 1))                                # horizontal flip

    M = cv2.getRotationMatrix2D((w//2, h//2), 10, 1.0)
    aug.append(cv2.warpAffine(img, M, (w, h)))                  # rotate +10

    M2 = cv2.getRotationMatrix2D((w//2, h//2), -10, 1.0)
    aug.append(cv2.warpAffine(img, M2, (w, h)))                 # rotate -10

    aug.append(cv2.convertScaleAbs(img, alpha=1.3, beta=15))    # brighter
    aug.append(cv2.convertScaleAbs(img, alpha=0.7, beta=-10))   # darker

    return aug


def preprocess_eye_dataset(target=5000):
    """Balance, augment, split eye dataset."""
    eye_dir = Path("data/raw/eyes")

    # Find class folders
    class_folders = {}
    for folder in eye_dir.rglob("*"):
        if folder.is_dir():
            imgs = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))
            if imgs and len(imgs) > 10:
                name = folder.name.lower()
                key  = "Closed" if "close" in name or "closed" in name else "Open"
                if key not in class_folders:
                    class_folders[key] = []
                class_folders[key].extend(imgs)

    if not class_folders:
        print("[ERROR] Could not find Open/Closed eye folders.")
        print("  Expected structure: data/raw/eyes/Open/ and data/raw/eyes/Closed/")
        return False

    print(f"\n[INFO] Eye classes found: {list(class_folders.keys())}")

    balanced_dir = Path("data/balanced_eyes")
    for cls, images in class_folders.items():
        out_dir = balanced_dir / cls
        out_dir.mkdir(parents=True, exist_ok=True)

        # Limit original images
        if len(images) > target:
            images = random.sample(images, target)

        count = 0
        # Copy originals
        for img_path in tqdm(images, desc=f"  {cls} (originals)"):
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, config.EYE_IMG_SIZE)
            cv2.imwrite(str(out_dir / f"orig_{count}.jpg"), img)
            count += 1

        # Augment if needed
        aug_idx = 0
        while count < target:
            src = cv2.imread(str(random.choice(images)), cv2.IMREAD_GRAYSCALE)
            if src is None:
                continue
            src = cv2.resize(src, config.EYE_IMG_SIZE)
            for aug_img in augment_eye(src):
                if count >= target:
                    break
                cv2.imwrite(str(out_dir / f"aug_{aug_idx}.jpg"), aug_img)
                count += 1
                aug_idx += 1

        print(f"  {cls:10s} → {count} images (balanced)")

    # Split
    print("\n[INFO] Splitting eye dataset into train/val/test …")
    _split_dataset("data/balanced_eyes", "data/train/eyes", "data/val/eyes", "data/test/eyes")
    return True


# ══════════════════════════════════════════════════════════════════════════════
# AGE DATASET PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_age_dataset(target=1000):
    """Bin ages into groups, balance, split."""
    face_dir = Path("data/raw/faces")
    images   = list(face_dir.glob("**/*.jpg")) + list(face_dir.glob("**/*.png"))

    # Parse ages from filename
    bins   = config.AGE_BINS
    labels = config.AGE_LABELS
    groups = {label: [] for label in labels}

    for img_path in images:
        try:
            age = int(img_path.name.split("_")[0])
            for i, label in enumerate(labels):
                if bins[i] <= age < bins[i+1]:
                    groups[label].append((img_path, age))
                    break
        except (ValueError, IndexError):
            continue

    print("\n── Age Group Distribution ──────────────────────────")
    for label, imgs in groups.items():
        print(f"  {label:20s}  {len(imgs)} faces")
    print("────────────────────────────────────────────────────")

    balanced_dir = Path("data/balanced_faces")

    for label, items in groups.items():
        out_dir = balanced_dir / label
        out_dir.mkdir(parents=True, exist_ok=True)

        if not items:
            continue

        sampled = random.sample(items, min(target, len(items)))
        count   = 0

        for img_path, age in tqdm(sampled, desc=f"  {label[:15]}"):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.resize(img, config.FACE_IMG_SIZE)
            cv2.imwrite(str(out_dir / f"{age}_{count}.jpg"), img)
            count += 1

        print(f"  {label:20s} → {count} faces")

    print("\n[INFO] Splitting age dataset …")
    _split_dataset("data/balanced_faces", "data/train/faces", "data/val/faces", "data/test/faces")


def _split_dataset(src, train_out, val_out, test_out,
                   val_ratio=0.15, test_ratio=0.10):
    """Split a class-folder dataset into train/val/test."""
    for class_folder in Path(src).iterdir():
        if not class_folder.is_dir():
            continue
        cls_name = class_folder.name
        images   = list(class_folder.glob("*.jpg"))
        random.shuffle(images)

        n      = len(images)
        n_test = int(n * test_ratio)
        n_val  = int(n * val_ratio)

        splits = {
            train_out : images[n_test + n_val:],
            val_out   : images[n_test:n_test + n_val],
            test_out  : images[:n_test]
        }

        for out_base, split_imgs in splits.items():
            out = Path(out_base) / cls_name
            out.mkdir(parents=True, exist_ok=True)
            for img_path in split_imgs:
                shutil.copy(img_path, out / img_path.name)

        print(f"    {cls_name:20s}  train={len(splits[train_out])}  "
              f"val={len(splits[val_out])}  test={len(splits[test_out])}")


def verify_sample():
    """Show one preprocessed eye image."""
    sample_dir = Path("data/train/eyes")
    for cls_dir in sample_dir.iterdir():
        imgs = list(cls_dir.glob("*.jpg"))
        if imgs:
            img = cv2.imread(str(imgs[0]), cv2.IMREAD_GRAYSCALE)
            print(f"\n[✓] Sample eye image size : {img.shape}  class: {cls_dir.name}")
            break


if __name__ == "__main__":
    print("=" * 55)
    print("  STEP 3 — BALANCING, AUGMENTATION & SPLITTING")
    print("=" * 55)

    if not Path("data/raw/eyes").exists():
        print("[ERROR] Run step1_download_dataset.py first.")
        exit(1)

    print("\n── Processing Eye Dataset ───────────────────────────")
    ok = preprocess_eye_dataset(target=5000)

    if ok:
        print("\n── Processing Age Dataset ───────────────────────────")
        preprocess_age_dataset(target=1000)
        verify_sample()

    print("\n[✓] Preprocessing complete! Now run: python step4_train.py")
