# Vehicle Image Classification (Bus, Car, Motorcycle)

Three-class vehicle image classification project built with TensorFlow/Keras for the Dicoding "Klasifikasi Gambar" final submission.

## Model Overview

- **Final exported model**: **ResNet-18** (`tf.keras.Model`, Functional API with `Conv2D`, pooling, batch normalization, and skip connections), trained from scratch without pretrained weights.
- **Sequential CNN baseline**: `tf.keras.Sequential` (`Conv2D` + `MaxPooling2D` + `GlobalAveragePooling2D`), trained for baseline comparison.
- **Reference architecture**: `DenseNet-121` is kept in `src/notebook.py` and `notebooks/notebook.ipynb` as a code reference only and is not part of the final exported model.

## Dataset

- **Classes**: `bus`, `car`, `motorcycle` (3 classes).
- **Total images**: **14,632** images with non-uniform original resolutions, resized to `256x256` during preprocessing.
  - Train split: 11,701 images (`bus`: 2,879, `car`: 5,697, `motorcycle`: 3,125), balanced to **8,637** images (2,879 per class) by the training pipeline.
  - Validation split: 1,463 images.
  - Test split: 1,468 images.
- **In-notebook stratified split**: Following submission requirements, the notebook also performs a stratified 85/15 split (seed 42) of `train/` into **9,945** training images and **1,756** validation images while keeping `test/` as the test set, along with a cross-check of the final model on that split.
- Data augmentation is applied only to the training set.

## Evaluation Results

All figures below are taken directly from `reports/submission_metrics.json` and the completed evaluation logs:

| Model / Experiment | Standard Test Accuracy | 5x TTA Test Accuracy | Macro F1 | Notes |
|---|---|---|---|---|
| **ResNet-18 (final exported)** | **94.69%** | **95.03%** | **95.01%** | Best val: `94.53%`, train: `>99%`, stochastic TTA range: `95.03%` to `95.30%` |
| Sequential CNN baseline | 87.53% | 88.08% | 88.19% | Per-class TTA: `bus` 90.88%, `car` 85.29%, `motorcycle` 90.56% |
| Ensemble (baseline + ResNet-18 average) | 93.12% | - | 93.11% | Reported honestly as below single ResNet-18 due to imbalanced member strength and correlated errors |
| Weighted 4-predictor ensemble (experiment) | - | 94.96% | 94.90% | Validation-optimized weights via macro-F1 hill-climbing (`-0.94` weight on baseline standard as error canceller) |

### ResNet-18 Per-Class Accuracy (5x TTA)

- `bus`: `96.41%`
- `car`: `93.42%`
- `motorcycle`: `96.68%`

Best hyperparameters for ResNet-18 were selected via a 12-combination grid search over learning rate, batch size, label smoothing, and hard-mining ratio.

## Training Callbacks and Schedule

- `ModelCheckpoint` (saves best weights per epoch)
- `ReduceLROnPlateau`
- `EarlyStopping`
- `EMA` (Exponential Moving Average)
- `CSVLogger`
- `TensorBoard`
- Cosine decay learning rate schedule with warmup

## Export Formats

The final ResNet-18 model is exported in three formats:
- **SavedModel** (`saved_model/`)
- **TFLite** (`tflite/model.tflite` + `tflite/label.txt`)
- **TFJS** (`tfjs_model/model.json` + 11 weight shards)

Heavy exported weight binaries (~269 MB total across formats) live locally in `submission/` or external storage and are excluded from Git via `.gitignore`. See `models/README.md` for exact file sizes and `models/tflite/label.txt` and `models/tfjs_model/model.json` for tracked metadata.

## Project Structure

```text
Tugas2-KlasifikasiCitra/
├── models/
│   ├── tfjs_model/
│   │   └── model.json
│   ├── tflite/
│   │   └── label.txt
│   └── README.md
├── notebooks/
│   └── notebook.ipynb
├── reports/
│   └── submission_metrics.json
├── requirements/
│   └── requirements.txt
├── src/
│   ├── __init__.py
│   └── notebook.py
├── .editorconfig
├── .gitattributes
├── .gitignore
├── pyproject.toml
└── README.md
```

## How to Run (Google Colab / T4 GPU)

1. Open `notebooks/notebook.ipynb` in Google Colab with a **T4 GPU** runtime (`Python 3.10+`).
2. Install dependencies from `requirements/requirements.txt` (`tensorflow`, `numpy`, `matplotlib`, `tensorflowjs`, `scikit-learn`).
3. Mount Google Drive as instructed at the top of the notebook, pointing to the `tugas2-klasifikasi` folder in `MyDrive` containing the dataset and training artifacts.
4. Run cells sequentially from the configuration section. The grid search cells display saved results, and TTA evaluation runs 5x test-time augmentation.
5. The notebook includes a TFLite inference demo (`tflite/model.tflite`) displaying ground-truth labels, predicted labels, and per-class probabilities.
