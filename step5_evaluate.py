"""
step5_evaluate.py
------------------
Evaluates both trained models on test sets.

Outputs:
  • Confusion matrix for drowsiness model
  • Per-class accuracy for both models
  • Classification reports
  • Saves all charts to models/

Run:
    python step5_evaluate.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

os.makedirs("models", exist_ok=True)


def evaluate_drowsiness():
    print("\n── Evaluating Drowsiness Model ──────────────────────")
    if not Path(config.DROWSY_MODEL_PATH).exists():
        print("[ERROR] Drowsiness model not found. Run step4_train.py first.")
        return None

    model = load_model(config.DROWSY_MODEL_PATH)
    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        "data/test/eyes",
        target_size=config.EYE_IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    y_true = test_gen.classes
    names  = list(test_gen.class_indices.keys())

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")
    print("\n", classification_report(y_true, y_pred, target_names=names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds",
                xticklabels=names, yticklabels=names)
    plt.title("Drowsiness Model — Confusion Matrix", fontweight="bold", fontsize=13)
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("models/drowsiness_confusion_matrix.png", dpi=130)
    plt.show(); plt.close()
    print("[✓] Saved → models/drowsiness_confusion_matrix.png")

    np.save("models/drowsiness_eval.npy", {
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "classes": names
    })
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def evaluate_age():
    print("\n── Evaluating Age Prediction Model ──────────────────")
    if not Path(config.AGE_MODEL_PATH).exists():
        print("[ERROR] Age model not found. Run step4_train.py first.")
        return None

    model = load_model(config.AGE_MODEL_PATH)
    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        "data/test/faces",
        target_size=config.FACE_IMG_SIZE,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    y_pred = np.argmax(model.predict(test_gen, verbose=1), axis=1)
    y_true = test_gen.classes
    names  = list(test_gen.class_indices.keys())

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1-Score  : {f1*100:.2f}%")

    # Per-class accuracy bar
    per_cls = [accuracy_score(y_true[y_true==i], y_pred[y_true==i])
               if (y_true==i).sum() > 0 else 0 for i in range(len(names))]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(names, per_cls, color="#7788dd", edgecolor="#444", linewidth=0.6)
    ax.set_ylim(0, 1.1)
    ax.set_title("Age Model — Per-Class Accuracy", fontweight="bold")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    for i, v in enumerate(per_cls):
        ax.text(i, v + 0.02, f"{v:.0%}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig("models/age_per_class_accuracy.png", dpi=130)
    plt.show(); plt.close()
    print("[✓] Saved → models/age_per_class_accuracy.png")

    np.save("models/age_eval.npy", {
        "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "classes": names
    })
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 5 — MODEL EVALUATION")
    print("=" * 55)

    d = evaluate_drowsiness()
    a = evaluate_age()

    print("\n── Final Results ─────────────────────────────────────")
    if d: print(f"  Drowsiness Accuracy : {d['accuracy']*100:.2f}%  F1: {d['f1']*100:.2f}%")
    if a: print(f"  Age Accuracy        : {a['accuracy']*100:.2f}%  F1: {a['f1']*100:.2f}%")
    print("──────────────────────────────────────────────────────")
    print("\n[✓] Done! Now run: streamlit run app.py")
