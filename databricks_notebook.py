# Databricks notebook source
# Forest Fire Image Detection using CNN
# DAT804A Deep Learning Analytics — Distributed Prototype
#
# This notebook trains and evaluates a CNN for binary fire/nofire image classification.
# Spark is used for distributed dataset discovery, metadata analysis, and class balance
# inspection at scale. TensorFlow handles model training via the tf.data pipeline.

# COMMAND ----------
# Install Python dependencies not available by default on the Databricks cluster
%pip install tensorflow scikit-learn matplotlib numpy pandas pillow

# COMMAND ----------
# ── Imports ────────────────────────────────────────────────────────────────────
import os
import random
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from pyspark.sql import functions as F
from pyspark.sql.functions import col, when, regexp_extract
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ── Reproducibility ─────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── Configuration ────────────────────────────────────────────────────────────
DATA_DIR   = "/dbfs/FileStore/forest_fire_dataset"  # Dataset root on DBFS
SPARK_DIR  = "dbfs:/FileStore/forest_fire_dataset"  # Spark-compatible path (no /dbfs prefix)
IMG_SIZE   = (128, 128)
BATCH_SIZE = 32
EPOCHS     = 15
VAL_SPLIT  = 0.15
TEST_SPLIT = 0.15
MODEL_PATH = "/dbfs/FileStore/cnn_forest_fire_model.keras"

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — DISTRIBUTED DATASET DISCOVERY WITH SPARK
# Use PySpark's binaryFile reader to scan the entire dataset directory on DBFS.
# This is the distributed component: Spark parallelises file discovery across
# the cluster, which scales to millions of images without driver memory issues.
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("STEP 1: Distributed file discovery via Spark")
print("=" * 60)

# Read all image files from DBFS using the binaryFile source.
# 'pathGlobFilter' restricts discovery to image extensions.
# 'recursiveFileLookup' ensures subdirectories (fire/, nofire/) are scanned.
spark_df = (
    spark.read.format("binaryFile")
    .option("pathGlobFilter", "*.{jpg,jpeg,png}")
    .option("recursiveFileLookup", "true")
    .load(SPARK_DIR)
)

# ── Derive class label from file path ─────────────────────────────────────
# Extract 'fire' or 'nofire' from the parent directory name using regex.
# This runs as a distributed Spark transformation — no data is moved to driver.
spark_df = spark_df.withColumn(
    "class_name",
    when(col("path").contains("/fire/"), "fire")
    .when(col("path").contains("/nofire/"), "nofire")
    .otherwise("unknown")
).withColumn(
    "label",
    when(col("class_name") == "fire", 1).otherwise(0)
).withColumn(
    "file_size_kb",
    (col("length") / 1024).cast("int")
)

# ── Show sample of discovered files ──────────────────────────────────────
print(f"\nTotal images discovered by Spark: {spark_df.count()}")
display(spark_df.select("path", "class_name", "label", "file_size_kb").limit(10))

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — CLASS DISTRIBUTION ANALYSIS (DISTRIBUTED)
# Compute class balance statistics using Spark aggregations.
# Runs in parallel across the cluster — scales to any dataset size.
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 2: Class distribution analysis")
print("=" * 60)

class_counts = (
    spark_df
    .groupBy("class_name")
    .agg(
        F.count("*").alias("image_count"),
        F.avg("file_size_kb").alias("avg_size_kb"),
        F.min("file_size_kb").alias("min_size_kb"),
        F.max("file_size_kb").alias("max_size_kb"),
    )
    .orderBy("class_name")
)

display(class_counts)

# Collect totals to driver for further use
total_images = spark_df.count()
class_summary = {row["class_name"]: row["image_count"] for row in class_counts.collect()}
print(f"\nClass summary: {class_summary}")
print(f"Class imbalance ratio (fire:nofire): "
      f"{class_summary.get('fire', 0) / max(class_summary.get('nofire', 1), 1):.2f}:1")
print("\nNote: Class imbalance is addressed via data augmentation on the training set.")

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — COLLECT FILE PATHS TO DRIVER FOR TF PIPELINE
# After distributed discovery and analysis, collect the path list to the driver.
# TensorFlow's tf.data pipeline then handles image loading and augmentation.
# This hybrid approach leverages Spark for scalable I/O discovery and TF for
# optimised GPU-accelerated training.
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 3: Collecting paths to driver for TF pipeline")
print("=" * 60)

# Collect (path, label) pairs from Spark to Python driver.
# Convert Spark's 'dbfs:/' paths to '/dbfs/' format for local TF file I/O.
rows = spark_df.select("path", "label").collect()
data = [
    (row["path"].replace("dbfs:/", "/dbfs/"), row["label"])
    for row in rows
]

# Shuffle deterministically with fixed seed for reproducibility
random.shuffle(data)
print(f"Collected {len(data)} (path, label) pairs from Spark.")

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# DATA PROCESSING FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def split_data(data, val_split=0.15, test_split=0.15):
    """
    Split the dataset into train, validation, and test subsets.

    Test set is carved out first so it is never used during training or tuning.
    Splitting is deterministic given the earlier fixed-seed shuffle.

    Args:
        data       (list):  List of (path, label) pairs.
        val_split  (float): Fraction of total data for validation.
        test_split (float): Fraction of total data for test.

    Returns:
        tuple[list, list, list]: (train_data, val_data, test_data)
    """
    n          = len(data)
    test_size  = int(n * test_split)
    val_size   = int(n * val_split)
    test_data  = data[:test_size]
    val_data   = data[test_size:test_size + val_size]
    train_data = data[test_size + val_size:]
    return train_data, val_data, test_data


def decode_and_resize(path, label):
    """
    Decode an image file from DBFS and resize to target resolution.

    Normalises pixel values to [0, 1] for stable gradient flow during training.
    expand_animations=False avoids shape issues with any animated GIF files.

    Args:
        path  (tf.string): File path on DBFS.
        label (tf.int32):  Binary label (1=fire, 0=nofire).

    Returns:
        tuple[tf.Tensor, tf.int32]: (normalised float32 image, label)
    """
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0   # Normalise to [0, 1]
    return img, label


def augment(img, label):
    """
    Apply mild random augmentations to a training image.

    Augmentations simulate real-world variation (lighting changes, camera angle)
    while preserving the fire-related colour and texture features the model
    needs to learn. Applied only during training to prevent data leakage.

    Args:
        img   (tf.Tensor): Float32 image in [0, 1].
        label (tf.int32):  Binary label (unchanged).

    Returns:
        tuple[tf.Tensor, tf.int32]: (augmented image, label)
    """
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, max_delta=0.1)   # ±10% brightness
    img = tf.image.random_contrast(img, lower=0.9, upper=1.1)
    return img, label


def make_dataset(data, training=False):
    """
    Build an optimised tf.data.Dataset pipeline from (path, label) pairs.

    AUTOTUNE parallelises I/O-bound operations (decode, augment) with
    the GPU-bound training step, eliminating pipeline bottlenecks.

    Args:
        data     (list):  List of (file_path, label) pairs.
        training (bool):  If True, applies shuffle and augmentation.

    Returns:
        tf.data.Dataset: Batched, prefetched dataset.
    """
    paths  = [x[0] for x in data]
    labels = [x[1] for x in data]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        ds = ds.shuffle(buffer_size=len(data), seed=SEED)
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_cnn_model():
    """
    Build a Sequential CNN for binary fire/nofire classification.

    Architecture:
        4 × [Conv2D(ReLU, same padding) → MaxPool2D(2×2)]
        Flatten → Dense(128, ReLU) → Dropout(0.4) → Dense(1, Sigmoid)

    Design rationale:
        - 4 blocks with doubling filters (32→64→128→256) progressively learn
          from low-level edges to high-level fire semantics.
        - 'same' padding preserves dimensions through conv; MaxPool halves
          spatial resolution at each block (128→64→32→16→8).
        - Dropout(0.4) regularises the dense layer to prevent overfitting on
          the relatively small dataset (~1000 images).
        - Sigmoid + binary_crossentropy is appropriate for single-output
          binary classification.

    Returns:
        tf.keras.Model: Uncompiled Sequential model.
    """
    return models.Sequential([
        layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),

        # Block 1 — low-level features: edges, colour gradients
        layers.Conv2D(32,  (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 128×128 → 64×64

        # Block 2 — mid-level features: textures, smoke patterns
        layers.Conv2D(64,  (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 64×64 → 32×32

        # Block 3 — higher features: flame shapes, glow regions
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 32×32 → 16×16

        # Block 4 — semantic fire indicators over large receptive fields
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),   # 16×16 → 8×8

        layers.Flatten(),              # 8×8×256 = 16,384 features
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),           # Drop 40% of units to reduce overfitting
        layers.Dense(1, activation='sigmoid'),   # P(fire) ∈ [0, 1]
    ])

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — SPLIT DATA & BUILD TF PIPELINES
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 4: Building TF data pipelines")
print("=" * 60)

train_data, val_data, test_data = split_data(data, VAL_SPLIT, TEST_SPLIT)
print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")

train_ds = make_dataset(train_data, training=True)
val_ds   = make_dataset(val_data,   training=False)
test_ds  = make_dataset(test_data,  training=False)

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — BUILD, COMPILE & TRAIN MODEL
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 5: Training CNN")
print("=" * 60)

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

callbacks = [
    # Stop if val_loss doesn't improve for 4 epochs; restore best weights
    EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
    # Reduce LR by 0.3x if val_loss plateaus for 2 epochs
    ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, verbose=1),
    # Save best checkpoint by val_accuracy
    ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — EVALUATE ON TEST SET
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 6: Test set evaluation")
print("=" * 60)

results = model.evaluate(test_ds, verbose=0)
print(f"Test Loss      : {results[0]:.4f}")
print(f"Test Accuracy  : {results[1]:.4f}")
print(f"Test Precision : {results[2]:.4f}")
print(f"Test Recall    : {results[3]:.4f}")

y_true, y_pred = [], []
for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    preds = (preds.flatten() > 0.5).astype(int)   # Threshold at 0.5
    y_true.extend(labels.numpy())
    y_pred.extend(preds)

report = classification_report(y_true, y_pred, target_names=['nofire', 'fire'], output_dict=True)
cm     = confusion_matrix(y_true, y_pred)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=['nofire', 'fire']))
print("Confusion Matrix:")
print(cm)

# Save metrics to DBFS
metrics_summary = {
    'test_loss'             : float(results[0]),
    'test_accuracy'         : float(results[1]),
    'test_precision'        : float(results[2]),
    'test_recall'           : float(results[3]),
    'confusion_matrix'      : cm.tolist(),
    'classification_report' : report,
}

with open('/dbfs/FileStore/metrics_summary.json', 'w') as f:
    json.dump(metrics_summary, f, indent=4)
print("Saved metrics_summary.json to DBFS")

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — TRAINING CURVES
# ══════════════════════════════════════════════════════════════════════════════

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
plt.savefig('/dbfs/FileStore/training_history.png', dpi=150)
plt.show()
print("Saved training_history.png to DBFS")

# COMMAND ----------
# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — LOG RESULTS BACK TO SPARK FOR AUDITING
# Convert the final metrics into a Spark DataFrame and display.
# In a production pipeline this could be written to a Delta table for
# experiment tracking and model governance.
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("STEP 8: Logging metrics to Spark DataFrame")
print("=" * 60)

metrics_rows = [
    ("test_loss",      float(results[0])),
    ("test_accuracy",  float(results[1])),
    ("test_precision", float(results[2])),
    ("test_recall",    float(results[3])),
]

metrics_spark_df = spark.createDataFrame(metrics_rows, ["metric", "value"])
display(metrics_spark_df)

# Confusion matrix as Spark DataFrame
cm_rows = [
    ("True Negative (nofire predicted as nofire)", int(cm[0][0])),
    ("False Positive (nofire predicted as fire)",  int(cm[0][1])),
    ("False Negative (fire predicted as nofire)",  int(cm[1][0])),
    ("True Positive (fire predicted as fire)",     int(cm[1][1])),
]

cm_spark_df = spark.createDataFrame(cm_rows, ["description", "count"])
display(cm_spark_df)

print(f"\nModel saved to: {MODEL_PATH}")
print("Pipeline complete.")
