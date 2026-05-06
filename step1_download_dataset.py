"""
step1_download_dataset.py
--------------------------
Downloads TWO datasets from Kaggle:

  1. Drowsiness Detection Dataset (eye open/closed)
     kaggle.com/datasets/prasadvpatil/mrl-dataset
     ~20,000 eye images — Open / Closed classes

  2. UTKFace Dataset (for age prediction)
     kaggle.com/datasets/jangedoo/utkface-new
     ~20,000 face images labeled with age

HOW TO SET UP KAGGLE API KEY:
  1. Go to kaggle.com → Profile photo → Settings
  2. Scroll to "API" section → Click "Create New Token"
  3. kaggle.json downloads automatically
  4. Place it at: C:\\Users\\<you>\\.kaggle\\kaggle.json

Then run:
    python step1_download_dataset.py
"""

import os
import zipfile
from pathlib import Path
import config


def check_kaggle_key():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print("\n[ERROR] kaggle.json not found!")
        print(f"  Expected at: {kaggle_json}")
        print("\n  Steps to fix:")
        print("  1. Go to kaggle.com → Settings → API")
        print("  2. Click 'Create New Token'")
        print(f"  3. Place kaggle.json at: {kaggle_json}")
        return False
    return True


def download_drowsiness_dataset():
    """Download MRL Eye Dataset — Open/Closed eye images."""
    out_dir = Path("data/raw/eyes")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[INFO] Downloading Drowsiness Eye Dataset (MRL Eye Dataset) …")
    print("[INFO] Size: ~180 MB — please wait …\n")

    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        "prasadvpatil/mrl-dataset",
        path=str(out_dir),
        unzip=True
    )
    print(f"[✓] Eye dataset → {out_dir}")


def download_age_dataset():
    """Download UTKFace dataset for age prediction."""
    out_dir = Path("data/raw/faces")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[INFO] Downloading UTKFace Dataset (age prediction) …")
    print("[INFO] Size: ~200 MB — please wait …\n")

    import kaggle
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(
        "jangedoo/utkface-new",
        path=str(out_dir),
        unzip=True
    )
    print(f"[✓] Face/age dataset → {out_dir}")


def show_dataset_info():
    """Print what was downloaded."""
    eye_dir  = Path("data/raw/eyes")
    face_dir = Path("data/raw/faces")

    print("\n── Downloaded Dataset Summary ───────────────────────────")

    if eye_dir.exists():
        classes = [f for f in eye_dir.iterdir() if f.is_dir()]
        for cls in classes:
            count = len(list(cls.glob("*.jpg"))) + len(list(cls.glob("*.png")))
            print(f"  Eyes  / {cls.name:15s}  {count} images")

    if face_dir.exists():
        count = len(list(face_dir.glob("**/*.jpg"))) + \
                len(list(face_dir.glob("**/*.png")))
        print(f"  Faces                    {count} images (age labels in filename)")

    print("─────────────────────────────────────────────────────────")
    print("\n[✓] Done! Now run: python step2_data_analysis.py")


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 1 — DOWNLOADING DROWSINESS + AGE DATASETS")
    print("=" * 55)

    if not check_kaggle_key():
        exit(1)

    try:
        download_drowsiness_dataset()
        download_age_dataset()
        show_dataset_info()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        print("\nManual download option:")
        print("  1. Drowsiness: kaggle.com/datasets/prasadvpatil/mrl-dataset")
        print("     → Extract into: data/raw/eyes/")
        print("     → Should have: data/raw/eyes/Open/ and data/raw/eyes/Closed/")
        print("")
        print("  2. Age: kaggle.com/datasets/jangedoo/utkface-new")
        print("     → Extract into: data/raw/faces/")
        print("     → Image names contain age: e.g. 25_0_2_20170116174525125.jpg")
