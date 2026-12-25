# Exported Model Artifacts

Large binary weights are not stored in this repository to keep Git history lightweight. Only small metadata files (`tflite/label.txt` and `tfjs_model/model.json`) are committed here. The full exported artifacts (~269 MB total across all formats) remain stored locally in `submission/` or external storage.

## Verified Exported Formats and Sizes

Verified against the local `submission/` directory:

| Artifact | Format | Exact Size | Notes |
|---|---|---|---|
| `best_model.keras` | Keras v3 native | 89,666,352 bytes (~85.5 MiB) | Best ResNet-18 checkpoint |
| `saved_model/` | TensorFlow SavedModel | 90,080,133 bytes (~85.9 MiB) | Includes `saved_model.pb`, `fingerprint.pb`, and `variables/` (`variables.data-00000-of-00001`, `variables.index`) |
| `tflite/model.tflite` | TensorFlow Lite | 44,672,236 bytes (~42.6 MiB) | Paired with `models/tflite/label.txt` (19 bytes: `bus`, `car`, `motorcycle`) |
| `tfjs_model/` | TensorFlow.js Layers | 44,706,666 bytes (~42.6 MiB / 44.7 MB) | `model.json` (46,678 bytes) plus 11 weight shards (`group1-shard1of11.bin` through `group1-shard11of11.bin`) |
