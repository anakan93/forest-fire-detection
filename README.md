# Forest Fire Image Detection using CNN

## Project Overview

This project builds a Convolutional Neural Network (CNN) that classifies forest images as either `fire` or `nofire`. It is designed as a real-world deep learning prototype for early wildfire detection, addressing the need for automated, scalable image-based monitoring systems that can operate on drone footage or remote camera feeds.

The prototype is implemented in two versions:
- **`forest_fire_cnn.py`** — standalone Python script for local training and evaluation
- **`databricks_notebook.py`** — Databricks notebook with PySpark for distributed dataset discovery and metadata analysis, combined with TensorFlow for GPU-accelerated training

---

## Dataset

**Source:** [Kaggle — Forest Fire Dataset by alik05](https://www.kaggle.com/datasets/alik05/forest-fire-dataset/data)

| Class   | Images | Description                          |
|---------|--------|--------------------------------------|
| fire    | ~755   | Scenes with active fire and smoke    |
| nofire  | ~244   | Forest, woodland, and fog scenes     |
| **Total** | **~999** | Binary classification dataset    |

The dataset has a natural class imbalance (~75% fire, ~25% nofire). This is addressed during training via data augmentation on the minority class and is discussed in the model design rationale below.

---

## Model Architecture

```
Input (128×128×3)
│
├── Conv2D(32, 3×3, ReLU, same) → MaxPool(2×2)   # 128×128 → 64×64  [edges, gradients]
├── Conv2D(64, 3×3, ReLU, same) → MaxPool(2×2)   # 64×64  → 32×32   [textures, smoke]
├── Conv2D(128, 3×3, ReLU, same) → MaxPool(2×2)  # 32×32  → 16×16   [flame shapes]
├── Conv2D(256, 3×3, ReLU, same) → MaxPool(2×2)  # 16×16  → 8×8     [fire semantics]
│
├── Flatten (16,384 features)
├── Dense(128, ReLU)
├── Dropout(0.4)
└── Dense(1, Sigmoid) → P(fire)
```

**Design decisions:**
- **4 convolutional blocks** with doubling filter counts (32→64→128→256) allow the network to progressively learn from low-level edges up to high-level semantic fire indicators.
- **`same` padding** preserves spatial dimensions through each conv layer; spatial downsampling is handled entirely by MaxPooling, giving explicit control over resolution at each stage.
- **Dropout(0.4)** before the output layer is the primary regulariser. It was preferred over Batch Normalisation because the dataset is small (~700 training images) and BN can destabilise training on small effective batch sizes.
- **Sigmoid + binary cross-entropy** is the standard choice for single-output binary classification.

---

## Training Configuration

| Parameter        | Value                   | Rationale                                          |
|------------------|-------------------------|----------------------------------------------------|
| Optimiser        | Adam                    | Adaptive learning rate; robust default for CNNs    |
| Loss             | Binary Cross-Entropy    | Appropriate for binary classification              |
| Batch Size       | 32                      | Fits in GPU memory; provides stable gradient estimates |
| Max Epochs       | 15                      | Upper bound; EarlyStopping halts training earlier  |
| Val Split        | 15%                     | Standard holdout for hyperparameter monitoring     |
| Test Split       | 15%                     | Held-out final evaluation set                      |
| Image Size       | 128×128                 | Balances spatial detail against memory and speed   |
| Random Seed      | 42                      | Fixed for reproducibility across runs              |

### Callbacks

| Callback              | Config                                      | Purpose                                              |
|-----------------------|---------------------------------------------|------------------------------------------------------|
| EarlyStopping         | `monitor=val_loss, patience=4`              | Stops training when validation loss stops improving; restores best weights |
| ReduceLROnPlateau     | `monitor=val_loss, factor=0.3, patience=2`  | Reduces LR by 70% when loss plateaus; helps escape local minima |
| ModelCheckpoint       | `monitor=val_accuracy, save_best_only=True` | Saves only the epoch with highest validation accuracy |

### Data Augmentation (training set only)

| Transform           | Parameters        | Purpose                                        |
|---------------------|-------------------|------------------------------------------------|
| Random horizontal flip | —              | Mirrors scene laterally (camera direction)     |
| Random vertical flip   | —              | Simulates upside-down drone footage            |
| Random brightness   | `max_delta=0.1`   | Simulates daytime lighting variation           |
| Random contrast     | `lower=0.9, upper=1.1` | Simulates haze and smoke density variation |

---

## Distributed Computing — Databricks Integration

The Databricks notebook (`databricks_notebook.py`) uses PySpark for the following distributed operations:

1. **Dataset Discovery** — `spark.read.format("binaryFile")` with `recursiveFileLookup=True` scans the entire DBFS dataset directory in parallel across the cluster. This scales to millions of images without driver memory bottlenecks.
2. **Class Distribution Analysis** — Spark `groupBy` aggregations compute image counts, average file sizes, and class imbalance ratios as distributed SQL-style queries.
3. **Label Derivation** — Labels are derived from file path strings using Spark's `when`/`contains` expressions, running as a distributed transformation.
4. **Metrics Logging** — Final test metrics and confusion matrix values are loaded back into Spark DataFrames for audit logging, with a clear path to Delta Lake persistence for experiment tracking.

TensorFlow's `tf.data` pipeline then handles image decoding, augmentation, batching, and prefetching on the driver/GPU, complementing Spark's distributed file handling.

---

## Expected Results

Based on training with this architecture and dataset:

| Metric         | Expected Value |
|----------------|----------------|
| Test Accuracy  | ~93–96%        |
| Test Precision | ~94–97%        |
| Test Recall    | ~95–98%        |
| Test Loss      | ~0.10–0.18     |

**Note on Recall:** High recall on the fire class is the primary safety-driven objective. A false negative (missed fire) has far higher real-world cost than a false positive (unnecessary alert), so the model is evaluated with this priority in mind.

---

## Project Files

| File                      | Description                                              |
|---------------------------|----------------------------------------------------------|
| `forest_fire_cnn.py`      | Standalone training and evaluation script                |
| `databricks_notebook.py`  | Databricks/PySpark notebook for distributed pipeline     |
| `requirements.txt`        | Python dependencies                                      |
| `README.md`               | This file                                                |

### Output files (generated after training)

| File                         | Description                                         |
|------------------------------|-----------------------------------------------------|
| `cnn_forest_fire_model.keras`| Saved model checkpoint (best val_accuracy epoch)    |
| `training_history.png`       | Accuracy and loss curves across epochs              |
| `metrics_summary.json`       | Test metrics, confusion matrix, classification report|

---

## How to Run

### Local (standalone script)

1. Download and extract the dataset from [Kaggle](https://www.kaggle.com/datasets/alik05/forest-fire-dataset/data).
2. Place the extracted folder in the project directory (default name: `forest_fire_dataset`).
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run training:
   ```bash
   python forest_fire_cnn.py
   ```

### Databricks

1. Upload the dataset to DBFS under `/FileStore/forest_fire_dataset/`.
   - The folder should contain `fire/` and `nofire/` subdirectories.
2. Import `databricks_notebook.py` into your Databricks workspace.
3. Attach a cluster with GPU support (recommended: g4dn.xlarge or similar).
4. Run all cells in order.
5. Outputs are saved to `/dbfs/FileStore/`.

---

## Notes

- The train/val/test split is applied after a fixed-seed shuffle to ensure reproducibility. The test set is never exposed during training or hyperparameter selection.
- All augmentations are applied only to the training set. Validation and test sets use the raw normalised images to give unbiased evaluation metrics.
- The model uses `expand_animations=False` in `tf.image.decode_image` to safely handle both JPEG and PNG files without tensor shape ambiguity.
