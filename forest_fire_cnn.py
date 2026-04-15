"""
forest_fire_cnn.py
==================
Binary image classifier for forest fire detection using a Convolutional Neural Network.

The model is trained on the Kaggle Forest Fire Dataset (alik05) and learns to distinguish
between 'fire' and 'nofire' images from visual features alone.

Usage:
    python forest_fire_cnn.py

Outputs:
    cnn_forest_fire_model.keras  — best model checkpoint (by val_accuracy)
    training_history.png         — accuracy and loss curves
    metrics_summary.json         — test metrics, confusion matrix, classification report
"""

import os
import json
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ── Reproducibility ────────────────────────────────────────────────────────────
# Fix all random seeds so results are consistent across runs.
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Hyperparameters & Paths ────────────────────────────────────────────────────
DATA_DIR   = "forest_fire_dataset"   # Root folder containing fire/ and nofire/ subfolders
IMG_SIZE   = (128, 128)              # Resize target — balances spatial detail vs. memory cost
BATCH_SIZE = 32                      # Standard mini-batch size; fits comfortably in GPU memory
EPOCHS     = 15                      # Max epochs; EarlyStopping will cut this short if needed
VAL_SPLIT  = 0.15                    # 15% of data reserved for validation
TEST_SPLIT = 0.15                    # 15% of data reserved for final evaluation
MODEL_PATH = "cnn_forest_fire_model.keras"


# ══════════════════════════════════════════════════════════════════════════════
# DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def find_class_dirs(base_dir):
    """
    Locate the fire and nofire subdirectories inside base_dir.

    Performs case-insensitive matching to handle variations such as
    'Fire', 'fireImages', 'NonFire', 'no_fire', etc.

    Args:
        base_dir (str): Path to the root dataset directory.

    Returns:
        tuple[str, str]: (fire_dir, nofire_dir) — the original folder names
                         as they appear on disk.

    Raises:
        ValueError: If either the fire or nofire folder cannot be identified.
    """
    subdirs   = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    lower_map = {d.lower(): d for d in subdirs}

    fire_dir   = None
    nofire_dir = None

    for key, original in lower_map.items():
        if key == 'fire' or key.endswith('fireimages') or key == 'fire_images':
            fire_dir = original
        elif 'nofire' in key or 'nonfire' in key or 'no_fire' in key or 'non_fire' in key:
            nofire_dir = original

    if fire_dir is None or nofire_dir is None:
        raise ValueError(
            f"Could not find fire/nofire folders in '{base_dir}'. Found: {subdirs}"
        )

    return fire_dir, nofire_dir


def collect_image_paths(base_dir):
    """
    Collect all image file paths and assign binary labels (fire=1, nofire=0).

    Scans both class subdirectories for .jpg, .jpeg, and .png files.
    The combined list is shuffled with the global SEED for reproducibility.

    Args:
        base_dir (str): Path to the root dataset directory.

    Returns:
        list[tuple[str, int]]: List of (file_path, label) pairs, shuffled.
    """
    fire_dir, nofire_dir = find_class_dirs(base_dir)
    fire_path   = os.path.join(base_dir, fire_dir)
    nofire_path = os.path.join(base_dir, nofire_dir)

    fire_files = [
        os.path.join(fire_path, f)
        for f in os.listdir(fire_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    nofire_files = [
        os.path.join(nofire_path, f)
        for f in os.listdir(nofire_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    # Label encoding: fire=1 (positive class), nofire=0
    data = [(fp, 1) for fp in fire_files] + [(fp, 0) for fp in nofire_files]
    random.shuffle(data)
    return data


def split_data(data, val_split=0.15, test_split=0.15):
    """
    Split the dataset into train, validation, and test subsets.

    Splitting is deterministic (relies on the earlier shuffle with fixed SEED).
    Test set is carved out first, then validation, then the remainder is training.
    This ordering ensures the test set is never seen during training or tuning.

    Args:
        data       (list):  List of (path, label) pairs.
        val_split  (float): Fraction of total data reserved for validation.
        test_split (float): Fraction of total data reserved for testing.

    Returns:
        tuple[list, list, list]: (train_data, val_data, test_data)
    """
    n         = len(data)
    test_size = int(n * test_split)
    val_size  = int(n * val_split)

    test_data  = data[:test_size]
    val_data   = data[test_size:test_size + val_size]
    train_data = data[test_size + val_size:]
    return train_data, val_data, test_data


# ══════════════════════════════════════════════════════════════════════════════
# TF.DATA PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def decode_and_resize(path, label):
    """
    Decode an image file from disk and resize it to the target resolution.

    Uses tf.image.decode_image with expand_animations=False to safely handle
    both JPEG and PNG formats without shape ambiguity from animated GIFs.
    Pixel values are normalised to [0, 1] to match standard CNN input ranges.

    Args:
        path  (tf.string): Scalar string tensor — path to the image file.
        label (tf.int32):  Binary label (1=fire, 0=nofire).

    Returns:
        tuple[tf.Tensor, tf.int32]: (image tensor of shape IMG_SIZE+(3,), label)
    """
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0   # Normalise: [0,255] → [0,1]
    return img, label


def augment(img, label):
    """
    Apply random augmentations to a training image to improve generalisation.

    Augmentations are kept mild to avoid distorting fire-specific colour and
    texture features (the orange/red palette is a primary detection signal).
    Only applied to the training set — validation and test sets are unchanged.

    Transformations:
        - Random horizontal flip (mirrors scene laterally)
        - Random vertical flip   (handles upside-down drone footage)
        - Random brightness ±10% (simulates lighting variation)
        - Random contrast  0.9–1.1x (simulates haze / smoke density variation)

    Args:
        img   (tf.Tensor): Float32 image tensor in [0, 1].
        label (tf.int32):  Binary label (unchanged by augmentation).

    Returns:
        tuple[tf.Tensor, tf.int32]: (augmented image, label)
    """
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, max_delta=0.1)
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    return img, label


def make_dataset(data, training=False):
    """
    Build a tf.data.Dataset pipeline from a list of (path, label) pairs.

    Pipeline order matters:
        1. Decode & resize (applied to all splits)
        2. Shuffle + augment (training only) — shuffling after decode avoids
           repeated augmentations on the same ordering each epoch
        3. Batch + prefetch — AUTOTUNE parallelises I/O with GPU computation

    Args:
        data     (list[tuple]): List of (file_path, label) pairs.
        training (bool):        If True, applies shuffling and augmentation.

    Returns:
        tf.data.Dataset: Batched, prefetched dataset ready for model.fit().
    """
    paths  = [x[0] for x in data]
    labels = [x[1] for x in data]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        # Shuffle the decoded dataset each epoch before augmenting
        ds = ds.shuffle(buffer_size=len(data), seed=SEED)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    # Batch and prefetch: overlaps data loading with model execution
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════

def build_cnn_model():
    """
    Build and return a Sequential CNN for binary fire/nofire classification.

    Architecture:
        4 × [Conv2D(ReLU, same padding) → MaxPool2D(2×2)]
        Flatten → Dense(128, ReLU) → Dropout(0.4) → Dense(1, Sigmoid)

    Design rationale:
        - 4 convolutional blocks progressively double the filter count
          (32 → 64 → 128 → 256), learning from low-level edges up to
          high-level fire semantics.
        - 'same' padding preserves spatial dimensions through each conv layer,
          ensuring MaxPooling alone controls the downsampling rate.
        - Dropout(0.4) before the output layer is the primary regulariser;
          it was preferred over BatchNorm because the dataset is relatively
          small and BN can destabilise training on small batches.
        - Sigmoid output with binary_crossentropy loss is appropriate for
          this single-output binary classification task.

    Returns:
        tf.keras.Model: Uncompiled Sequential model.
    """
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        # Block 1 — detects low-level features: edges, colour gradients
        layers.Conv2D(32,  (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 128×128 → 64×64

        # Block 2 — detects mid-level features: textures, smoke patterns
        layers.Conv2D(64,  (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 64×64 → 32×32

        # Block 3 — detects higher-level patterns: flame shapes, glow regions
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 32×32 → 16×16

        # Block 4 — detects semantic fire indicators across larger receptive fields
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 16×16 → 8×8

        layers.Flatten(),              # 8×8×256 = 16,384 features

        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),           # Regularisation: drop 40% of units during training
        layers.Dense(1, activation='sigmoid'),   # P(fire) in [0, 1]
    ])
    return model


# ══════════════════════════════════════════════════════════════════════════════
# VISUALISATION
# ══════════════════════════════════════════════════════════════════════════════

def plot_history(history):
    """
    Plot and save training/validation accuracy and loss curves.

    Generates a side-by-side figure with:
        - Left panel:  train vs. validation accuracy per epoch
        - Right panel: train vs. validation loss per epoch

    Useful for diagnosing overfitting (diverging train/val curves) and
    verifying that EarlyStopping triggered at the right point.

    Args:
        history (tf.keras.callbacks.History): History object returned by model.fit().

    Saves:
        training_history.png — saved to the current working directory.
    """
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'],     label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'],     label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    plt.close()
    print('Saved training_history.png')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """
    End-to-end pipeline: load data → build model → train → evaluate → save outputs.

    Steps:
        1. Collect image paths and labels from disk
        2. Split into train / validation / test sets
        3. Build tf.data pipelines with augmentation on train set
        4. Compile CNN with Adam optimiser and binary cross-entropy loss
        5. Train with EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint
        6. Evaluate on held-out test set
        7. Print classification report and confusion matrix
        8. Save metrics to metrics_summary.json
        9. Save training curves to training_history.png
    """
    # ── 1. Load & split data ───────────────────────────────────────────────
    data = collect_image_paths(DATA_DIR)
    train_data, val_data, test_data = split_data(data, VAL_SPLIT, TEST_SPLIT)

    print(f'Total images : {len(data)}')
    print(f'Train        : {len(train_data)}')
    print(f'Validation   : {len(val_data)}')
    print(f'Test         : {len(test_data)}')

    # ── 2. Build tf.data pipelines ─────────────────────────────────────────
    train_ds = make_dataset(train_data, training=True)
    val_ds   = make_dataset(val_data,   training=False)
    test_ds  = make_dataset(test_data,  training=False)

    # ── 3. Build & compile model ───────────────────────────────────────────
    model = build_cnn_model()
    model.summary()

    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall'),
        ]
    )

    # ── 4. Configure callbacks ─────────────────────────────────────────────
    callbacks = [
        # Stop training if val_loss does not improve for 4 consecutive epochs;
        # restore the best weights to avoid saving an overfit final state.
        EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),

        # Reduce LR by factor 0.3 if val_loss plateaus for 2 epochs.
        # Helps escape local minima without manual LR scheduling.
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, verbose=1),

        # Save the checkpoint with highest val_accuracy (not just the last epoch).
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
    ]

    # ── 5. Train ───────────────────────────────────────────────────────────
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    # ── 6. Evaluate on test set ────────────────────────────────────────────
    results = model.evaluate(test_ds, verbose=0)
    print(f'\nTest Loss      : {results[0]:.4f}')
    print(f'Test Accuracy  : {results[1]:.4f}')
    print(f'Test Precision : {results[2]:.4f}')
    print(f'Test Recall    : {results[3]:.4f}')

    # ── 7. Detailed classification metrics ────────────────────────────────
    y_true, y_pred = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        # Threshold at 0.5: P(fire) >= 0.5 → predict fire (1)
        preds = (preds.flatten() > 0.5).astype(int)
        y_true.extend(labels.numpy())
        y_pred.extend(preds)

    report = classification_report(y_true, y_pred, target_names=['nofire', 'fire'], output_dict=True)
    cm     = confusion_matrix(y_true, y_pred)

    print('\nClassification Report:')
    print(classification_report(y_true, y_pred, target_names=['nofire', 'fire']))
    print('Confusion Matrix:')
    print(cm)

    # ── 8. Save metrics ────────────────────────────────────────────────────
    metrics_summary = {
        'test_loss'              : float(results[0]),
        'test_accuracy'          : float(results[1]),
        'test_precision'         : float(results[2]),
        'test_recall'            : float(results[3]),
        'confusion_matrix'       : cm.tolist(),
        'classification_report'  : report,
    }

    with open('metrics_summary.json', 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    print('Saved metrics_summary.json')

    # ── 9. Plot training curves ────────────────────────────────────────────
    plot_history(history)
    print(f'Saved model to: {MODEL_PATH}')


if __name__ == '__main__':
    main()
