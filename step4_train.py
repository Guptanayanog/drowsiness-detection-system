"""
step4_train.py
---------------
Trains TWO CNN models:

  Model 1 — Drowsiness Detector
    Input  : 24x24 grayscale eye image
    Output : Open (awake) / Closed (drowsy)
    Saved  : models/drowsiness_model.h5

  Model 2 — Age Predictor
    Input  : 128x128 RGB face image
    Output : 7 age group classes
    Saved  : models/age_model.h5

Run:
    python step4_train.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout,
    BatchNormalization, GlobalAveragePooling2D, Input
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

os.makedirs("models", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURES
# ══════════════════════════════════════════════════════════════════════════════

def build_drowsiness_model() -> tf.keras.Model:
    """
    Lightweight CNN for 24x24 grayscale eye images.
    Fast inference needed for real-time video detection.
    """
    model = Sequential([
        Input(shape=(24, 24, 1)),

        # Block 1
        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 2
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        GlobalAveragePooling2D(),
        Dropout(0.4),

        # Classifier
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(2, activation="softmax")    # [Closed, Open]
    ], name="DrowsinessDetector_CNN")

    model.compile(
        optimizer=Adam(config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def build_age_model(num_classes: int) -> tf.keras.Model:
    """
    CNN for 128x128 RGB face images → 7 age group classes.
    """
    model = Sequential([
        Input(shape=(128, 128, 3)),

        # Block 1
        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(32, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.2),

        # Block 2
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        Conv2D(64, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.25),

        # Block 3
        Conv2D(128, (3,3), activation="relu", padding="same"),
        BatchNormalization(),
        MaxPooling2D(2, 2),
        Dropout(0.3),

        # Classifier
        GlobalAveragePooling2D(),
        Dense(256, activation="relu"),
        BatchNormalization(),
        Dropout(0.4),
        Dense(num_classes, activation="softmax")
    ], name="AgePredictor_CNN")

    model.compile(
        optimizer=Adam(config.LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
# DATA GENERATORS
# ══════════════════════════════════════════════════════════════════════════════

def get_eye_generators():
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    val_gen = ImageDataGenerator(rescale=1./255)

    train = train_gen.flow_from_directory(
        "data/train/eyes",
        target_size=config.EYE_IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical"
    )
    val = val_gen.flow_from_directory(
        "data/val/eyes",
        target_size=config.EYE_IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    test = val_gen.flow_from_directory(
        "data/test/eyes",
        target_size=config.EYE_IMG_SIZE,
        color_mode="grayscale",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    return train, val, test


def get_face_generators():
    train_gen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        horizontal_flip=True,
        zoom_range=0.1,
        brightness_range=[0.8, 1.2]
    )
    val_gen = ImageDataGenerator(rescale=1./255)

    train = train_gen.flow_from_directory(
        "data/train/faces",
        target_size=config.FACE_IMG_SIZE,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical"
    )
    val = val_gen.flow_from_directory(
        "data/val/faces",
        target_size=config.FACE_IMG_SIZE,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    test = val_gen.flow_from_directory(
        "data/test/faces",
        target_size=config.FACE_IMG_SIZE,
        color_mode="rgb",
        batch_size=config.BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    return train, val, test


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def get_callbacks(model_path):
    return [
        ModelCheckpoint(model_path, monitor="val_accuracy",
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=4, min_lr=1e-6, verbose=1)
    ]


def plot_history(history, title, filename):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history.history["accuracy"],     label="Train", color="#4488cc", lw=2)
    axes[0].plot(history.history["val_accuracy"], label="Val",   color="#cc5544", lw=2, ls="--")
    axes[0].set_title(f"{title} — Accuracy", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1); axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"],     label="Train", color="#44aa66", lw=2)
    axes[1].plot(history.history["val_loss"], label="Val",   color="#aa6644", lw=2, ls="--")
    axes[1].set_title(f"{title} — Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"models/{filename}", dpi=130)
    plt.show()
    plt.close()
    print(f"[✓] Saved → models/{filename}")


def train_drowsiness():
    print("\n── Training Drowsiness Detection Model ──────────────")
    if not Path("data/train/eyes").exists():
        print("[ERROR] Eye training data not found. Run step3_preprocess.py first.")
        return

    train_gen, val_gen, test_gen = get_eye_generators()
    print(f"  Train: {train_gen.samples}  Val: {val_gen.samples}  Test: {test_gen.samples}")
    print(f"  Classes: {train_gen.class_indices}")

    model = build_drowsiness_model()
    model.summary()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.EPOCHS,
        callbacks=get_callbacks(config.DROWSY_MODEL_PATH)
    )

    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\n  [✓] Test Accuracy : {acc*100:.2f}%")
    print(f"  [✓] Model saved   → {config.DROWSY_MODEL_PATH}")

    plot_history(history, "Drowsiness Model", "drowsiness_training.png")

    np.save("models/eye_class_indices.npy", train_gen.class_indices)
    return acc


def train_age():
    print("\n── Training Age Prediction Model ─────────────────────")
    if not Path("data/train/faces").exists():
        print("[ERROR] Face training data not found. Run step3_preprocess.py first.")
        return

    train_gen, val_gen, test_gen = get_face_generators()
    print(f"  Train: {train_gen.samples}  Val: {val_gen.samples}  Test: {test_gen.samples}")
    print(f"  Age groups: {list(train_gen.class_indices.keys())}")

    model = build_age_model(train_gen.num_classes)
    model.summary()

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=config.EPOCHS,
        callbacks=get_callbacks(config.AGE_MODEL_PATH)
    )

    loss, acc = model.evaluate(test_gen, verbose=0)
    print(f"\n  [✓] Test Accuracy : {acc*100:.2f}%")
    print(f"  [✓] Model saved   → {config.AGE_MODEL_PATH}")

    plot_history(history, "Age Prediction Model", "age_training.png")

    np.save("models/age_class_indices.npy", train_gen.class_indices)
    return acc


if __name__ == "__main__":
    print("=" * 55)
    print("   STEP 4 — MODEL TRAINING (DROWSINESS + AGE)")
    print("=" * 55)
    gpu = len(tf.config.list_physical_devices("GPU")) > 0
    print(f"[INFO] GPU: {'Available ✓' if gpu else 'Not found — using CPU (slower)'}\n")

    acc1 = train_drowsiness()
    acc2 = train_age()

    print("\n── Final Summary ─────────────────────────────────────")
    if acc1: print(f"  Drowsiness Model Accuracy : {acc1*100:.2f}%")
    if acc2: print(f"  Age Model Accuracy        : {acc2*100:.2f}%")
    print("──────────────────────────────────────────────────────")
    print("\n[✓] Training complete! Now run: python step5_evaluate.py")
