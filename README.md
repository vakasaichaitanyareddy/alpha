# ASL Alphabet Recognition (100% Local, Zero External APIs)

Local American Sign Language (ASL) alphabet recognition project using the Kaggle dataset (`A`–`Z`, `del`, `nothing`, `space`). It contains three models with different input and output behavior:

1. **Model 1 — TensorFlow/Keras CNN (`src/train_cnn.py`)**: Two-stage pipeline using MediaPipe Hands to extract padded square `128×128` hand crops, then classifying crops with a BatchNorm + Dropout CNN.
2. **Model 2 — PyTorch YOLOv5 (`src/train_yolo.py`)**: Single-stage object detector trained on auto-generated MediaPipe normalized bounding boxes via a local `E:\alpha\yolov5` clone.
3. **Model 3 — Landmark ResNet-MLP (`src/train_landmarks.py`)**: Classifies detected hand landmarks. It has 28 sign outputs; `nothing` is represented by the inference state “No hand,” since no landmarks exist for that class. Optional webcam calibration can add an `unknown` output.

The full landmark checkpoint reaches **99.32% accuracy / 99.22% macro F1** on 6,609 held-out detected-hand samples across 28 classes. Its compiled model-only CPU forward pass averages **0.80 ms** (1,254 inferences/s); this excludes MediaPipe and webcam capture. See [the full benchmark](reports/benchmark.md).

The CNN and YOLO datasets use the canonical 29-class mapping for their respective training formats. The landmark classifier deliberately excludes `nothing`; matching class fingerprints do not mean the models solve identical tasks.

> **Offline / Privacy Guarantee:** Zero external APIs, zero cloud inference calls, zero telemetry (`WANDB_MODE=disabled`, `COMET_MODE=disabled`, `CLEARML_OFF=1`). All caches and temp directories stay inside `E:\alpha\.cache`.

---

## Project Layout

```text
E:\alpha\
├── archive.zip                          # Original Kaggle zip (kept untouched)
├── config.py                            # Centralized paths, hyperparameters, SHA-256 class checker, --preflight
├── requirements.txt                     # Isolated .venv pinned dependencies (NumPy 1.x ABI compatible)
├── README.md                            # This guide
├── scripts/
│   ├── __init__.py
│   └── prepare_dataset.py               # Safe unzip, image checks, MediaPipe crops + YOLO labels, canonical class files
├── src/
│   ├── __init__.py
│   ├── train_cnn.py                     # Model 1: Keras CNN + plots + confusion matrix + metrics.json
│   ├── train_yolo.py                    # Model 2: Local YOLOv5 train.py/val.py wrapper + metrics.json
│   ├── train_landmarks.py               # Model 3: ResNet-MLP over MediaPipe geometric features
│   ├── landmark_runtime.py              # Shared compiled inference helper
│   ├── benchmark.py                     # Side-by-side quality/size/latency/FPS comparison -> reports/benchmark.md
│   └── webcam_infer.py                  # Live OpenCV webcam inference (--model cnn | yolo | landmarks)
├── data/                                # Created by prepare_dataset.py
│   ├── raw/asl_alphabet_train/asl_alphabet_train/
│   ├── classes.json                     # Single canonical mapping (source of truth)
│   ├── classes.txt                      # Same 29 classes, 1 per line (index = line number)
│   ├── prepare_report.json              # Per-class stats, unreadable files, zero-hand counts
│   ├── cnn/{train,val,test}/<class>/    # 128x128 square hand crops (full-frame for 'nothing')
│   └── yolo/{images,labels}/{train,val,test}/ + data.yaml
├── models/
│   ├── cnn/                             # best_cnn.keras, training_curves.png, confusion_matrix.png, metrics.json
│   ├── yolo/                            # best.pt, metrics.json, runs/
│   └── landmarks/full_28/               # Full-data 28-class checkpoint, feature metadata, and metrics
├── reports/
│   └── benchmark.md                     # Generated side-by-side Markdown table
├── yolov5/                              # Local clone of ultralytics/yolov5 (created in setup)
├── .venv/                               # Isolated Python 3.11 virtual environment (never touches global Python)
└── .cache/                              # Local pip, matplotlib, torch, keras, and temp caches
```

---

## Step 1 — Strict Environment Isolation (PowerShell)

Host Python 3.11.0 currently has `torch==2.2.2` paired with `torchvision==0.22.1` (an incompatible pair: `torchvision 0.22.1` expects `torch 2.7.x`). **Do not mutate global Python.** Create an isolated `.venv` inside `E:\alpha` and redirect all caches to `E:\alpha\.cache` so `C:\` does not fill up:

```powershell
Set-Location E:\alpha

# Create & activate isolated virtual environment
python -m venv E:\alpha\.venv
E:\alpha\.venv\Scripts\Activate.ps1

# Redirect pip / ML / temp caches onto E:\alpha
New-Item -ItemType Directory -Force E:\alpha\.cache\pip, E:\alpha\.cache\tmp, E:\alpha\.cache\matplotlib, E:\alpha\.cache\torch, E:\alpha\.cache\keras | Out-Null
$env:PIP_CACHE_DIR = "E:\alpha\.cache\pip"
$env:TEMP = "E:\alpha\.cache\tmp"
$env:TMP = "E:\alpha\.cache\tmp"
$env:MPLCONFIGDIR = "E:\alpha\.cache\matplotlib"
$env:TORCH_HOME = "E:\alpha\.cache\torch"
$env:KERAS_HOME = "E:\alpha\.cache\keras"

# Install pinned, mutually compatible versions inside .venv ONLY
python -m pip install --upgrade pip
pip install -r E:\alpha\requirements.txt

# Check dependency consistency & run project preflight check
pip check
python E:\alpha\config.py --preflight

# Clone YOLOv5 locally (one-time setup; no cloud API calls at runtime)
git clone https://github.com/ultralytics/yolov5.git E:\alpha\yolov5
```

> **Optional GPU note:** `requirements.txt` installs CPU PyTorch from PyPI. If you have an NVIDIA GPU (e.g., CUDA 11.8/12.1), install `torch==2.2.2 torchvision==0.17.2` from the matching PyTorch wheel index **before** running `pip install -r requirements.txt` (or keep `--device cpu`).

---

## Step 2 — Smoke-Test Dataset Preparation First (100 images/class)

Always validate the pipeline on a small subset before processing all 87,000 images:

```powershell
# Extracts archive.zip safely on first run (if data/raw/... does not exist)
# and processes 100 images per class = 2,900 images total.
python scripts\prepare_dataset.py --max-per-class 100 --overwrite

# Inspect canonical class mapping and preparation report
Get-Content data\classes.txt
Get-Content data\prepare_report.json | Select-Object -First 80

# Spot-check a few CNN crops and YOLO labels
Get-ChildItem data\cnn\train\A | Select-Object -First 5 Name, Length
Get-ChildItem data\yolo\labels\train -Filter "A_*" | Select-Object -First 3 | ForEach-Object { $_.Name; Get-Content $_.FullName }
Get-ChildItem data\yolo\labels\train -Filter "nothing_*" | Select-Object -First 2 | ForEach-Object { "$($_.Name) size=$($_.Length) bytes (empty=expected background)" }
```

Once the smoke test looks good, run the **full dataset** (all 87,000 images — add `--no-extract` since `archive.zip` is already extracted):

```powershell
python scripts\prepare_dataset.py --no-extract --overwrite
```

---

## Step 3 — Train the Models

### Model 1 — TensorFlow/Keras CNN
```powershell
# Quick smoke test (few epochs on 100/class dataset)
python src\train_cnn.py --epochs 5 --batch-size 32 --device auto

# Full run
python src\train_cnn.py --epochs 30 --batch-size 32 --lr 0.001 --patience 6 --device auto
```

Outputs in `models\cnn\`: `best_cnn.keras`, `training_curves.png`, `confusion_matrix.png`, `metrics.json`.

### Model 2 — Local YOLOv5 Clone
```powershell
# Option A (100% offline from scratch, zero weight download):
python src\train_yolo.py --weights "" --cfg yolov5s.yaml --epochs 10 --batch-size 16 --img-size 416 --device cpu --workers 2 --exist-ok

# Option B (transfer learning if you place yolov5s.pt locally in E:\alpha\yolov5\yolov5s.pt):
python src\train_yolo.py --weights yolov5s.pt --epochs 30 --batch-size 16 --img-size 416 --device cpu --workers 2 --exist-ok
```

Outputs in `models\yolo\`: `best.pt`, `metrics.json`, and YOLOv5 logs under `models\yolo\runs\`.

### Model 3 — Landmark ResNet-MLP
```powershell
# Extract detected-hand landmarks from all 3,000 images per class
python -m scripts.extract_landmarks --source-dir data\raw\asl_alphabet_train\asl_alphabet_train --source-layout raw_class_dirs --max-per-class 0 --output-dir data\landmarks\full

# Train the 28 detected-hand sign classes; keep the prior checkpoint intact
python src\train_landmarks.py --no-calib --device cpu --data-dir data\landmarks\full --output-dir models\landmarks\full_28
```

The landmark classifier excludes `nothing`: no-hand frames have no landmark vector. Its test metrics therefore cover the 28 detected-hand sign classes, and webcam inference reports “No hand” when MediaPipe finds none. Add `--mirror-augment` only if a separate holdout shows mirrored samples keep their labels valid. For webcam calibration, collect multiple sessions and signers, and keep final evaluation sessions out of calibration.

---

## Step 4 — Side-by-Side Benchmark

```powershell
python src\benchmark.py --warmup 10 --runs 50 --device cpu
Get-Content reports\benchmark.md
```

This report includes CNN, landmark, and YOLO quality metrics, checkpoint sizes, and model-only latency. The classifier accuracy and detector mAP measure different tasks, so the table is not a direct accuracy ranking. The landmark timing uses precomputed features and excludes MediaPipe; it is not end-to-end webcam FPS. Check each report's sample count and classes evaluated; the landmark metrics exclude `nothing`.

---

## Step 5 — Live Local Webcam Inference

```powershell
# Model 1: MediaPipe Hands -> padded 128x128 crop -> Keras CNN
python src\webcam_infer.py --model cnn --camera 0 --smooth-window 7

# Model 2: Local YOLOv5 DetectMultiBackend (no torch.hub remote download)
python src\webcam_infer.py --model yolo --camera 0 --smooth-window 7 --conf-thresh 0.35

# Model 3: MediaPipe landmarks -> geometric features -> full-data 28-class ResNet-MLP
python src\webcam_infer.py --model landmarks --camera 0 --smooth-window 7

# Save a short annotated MP4 while the live window runs (roughly 10–15 seconds)
python src\webcam_infer.py --model landmarks --camera 0 --smooth-window 7 --record-output assets\landmark-demo.mp4 --max-frames 360
```

The recording includes the live `HAND: DETECTED` / `HAND: NONE` status and Top-3 predictions. To embed a proof clip in this README, convert the MP4 to a compact GIF and add it under `assets/`.

- Press **`q`** or **`ESC`** to exit cleanly.
- Press **`r`** to reset the rolling majority-vote buffer.
- Add `--mirror` if you prefer a selfie-style mirrored preview (**caveat:** mirroring flips ASL handedness).

## Automated Tests and GitHub Actions

Run the lightweight unit suite locally without installing the training stack or downloading the dataset:

```powershell
python -m pip install -r requirements-test.txt
python -m pytest -q
```

GitHub Actions runs the same tests on pushes and pull requests targeting `main`. The suite covers class-map integrity, safe ZIP extraction, box and split helpers, landmark feature shapes, and webcam vote smoothing. It does not require a camera, model checkpoint, dataset, or the local YOLOv5 clone.

---

## Class-Index Alignment Rules (Critical)

1. `scripts/prepare_dataset.py` writes **`data/classes.json`** and **`data/classes.txt`** once from ASCII-sorted class directory names (`['A'..'Z', 'del', 'nothing', 'space']`, indices `0..28`).
2. Every downstream script calls `config.load_canonical_classes()`, which cross-checks that `classes.json` and `classes.txt` match identically and computes a **SHA-256 fingerprint** (`classes_sha256`).
3. **`src/train_cnn.py`** passes `class_names=classes` explicitly to `image_dataset_from_directory()` so Keras never re-infers shifted indices.
4. **`src/train_yolo.py`** asserts that `data/yolo/data.yaml`'s `nc` and `names` match `classes.json` byte-for-byte before launching YOLOv5.
5. **`src/benchmark.py`** checks available model metric files against the canonical `classes_sha256`. This checks class ordering only, not task equivalence.

---

## Known Caveats

- **`nothing` class behavior differs by model:** CNN trains on full-frame `nothing` images. YOLO uses those images as background, not as a predicted `nothing` class. The landmark model excludes `nothing` because it requires detected hand landmarks; webcam inference reports “No hand” when MediaPipe detects none. A detected resting hand is not guaranteed to be classified as `nothing`.
- **Non-`nothing` zero-hand skips:** On images of actual signs where MediaPipe fails to detect a hand, the script logs the count in `data/prepare_report.json` and skips the sample so neither model trains on missing/unreliable crops.
- **Static Kaggle vs. live webcam domain shift:** The Kaggle ASL Alphabet dataset has controlled backgrounds, lighting, and mostly centered single-hand framing. Real-world webcams introduce motion blur, cluttered backgrounds, varied skin tones/lighting, and left-vs-right hand differences. Expect live webcam accuracy to be lower than held-out Kaggle test accuracy unless you fine-tune on webcam frames collected in your own environment.
- **Dynamic letters (`J`, `Z`):** ASL `J` and `Z` are motion signs represented as static snapshots in this dataset.
- **Benchmark scope:** `benchmark.py` times CNN, landmark, and YOLO model forward passes only (`batch=1`), not full webcam pipelines. Landmark timing uses precomputed features; live FPS also includes camera capture, MediaPipe, preprocessing, overlays, and display.
- **Mirror augmentation:** Landmark horizontal mirroring is disabled by default because it can change sign orientation while retaining the original label. Enable it only after validating the affected signs on a separate holdout.

---

## How It Works (Module Walkthrough)

1. **`config.py`**
   - Defines all paths relative to `PROJECT_ROOT` (portable to external drives or Colab/Drive).
   - Stores `SEED=42`, `SPLITS=(0.8, 0.1, 0.1)`, `IMG_SIZE=128`, `YOLO_IMG_SIZE=416`, `CROP_MARGIN=0.18`.
   - `configure_local_caches()` redirects pip, matplotlib, torch, keras, and temp files to `E:\alpha\.cache` and disables tracker telemetry.
   - `load_canonical_classes()` validates `classes.json` vs `classes.txt` and returns `(classes, sha256)`.
   - `--preflight` inspects venv isolation, installed versions, NumPy/PyTorch ABI compatibility, MediaPipe `mp.solutions.hands`, and CPU/GPU backends.

2. **`scripts/prepare_dataset.py`**
   - Guards zip extraction against path-traversal (`Zip Slip`) entries.
   - Validates every file (non-zero byte size + valid 3-channel OpenCV decode).
   - Converts MediaPipe's 21 normalized landmarks `(x, y) ∈ [0, 1]` to a padded box (`margin=0.18`), clamped to `[0, 1]`.
   - **YOLO label normalization:** `x_center = (x_min + x_max)/2`, `y_center = (y_min + y_max)/2`, `width = x_max - x_min`, `height = y_max - y_min`.
   - **CNN crop:** Builds a square-centered crop around the padded hand box (avoiding aspect-ratio distortion of narrow signs like `I` or `L`) and resizes to `(128, 128, 3)` with `cv2.INTER_AREA`.
   - Uses deterministic seeded per-class shuffling for reproducible `80/10/10` splits.

3. **`src/train_cnn.py`**
   - Input tensor `(B, 128, 128, 3)` RGB `float32` in `[0, 255]`.
   - On-device augmentation (`RandomRotation`, `RandomZoom`, `RandomTranslation`, `RandomContrast`; horizontal flip **off by default** to preserve ASL handedness).
   - Built-in `Rescaling(1/255)` inside the `.keras` graph so training, benchmarking, and webcam inference share identical scaling.
   - 4 conv blocks (`32 → 64 → 128 → 256`, `Conv2D → BatchNorm → ReLU → Conv2D → BatchNorm → ReLU → MaxPool → Dropout`) → `GlobalAveragePooling2D` → `Dense(256)` → `Dense(29, softmax)`.
   - Saves best `val_accuracy` checkpoint (`ModelCheckpoint`), stops early on `val_loss` plateau (`EarlyStopping`), halves LR on plateau (`ReduceLROnPlateau`), and exports plots + test `metrics.json`.

4. **`src/train_yolo.py`**
   - Verifies `data.yaml` class order against canonical class files.
   - Launches `yolov5/train.py` and `yolov5/val.py` via `sys.executable` (stays strictly inside `.venv`).
   - Copies the winning `best.pt` to `models/yolo/best.pt` and parses `val.py` summary metrics (`precision`, `recall`, `mAP@0.5`, `mAP@0.5:0.95`) with a `results.csv` fallback.

5. **`src/train_landmarks.py`**
   - Trains a 28-class classifier for signs with detected hand landmarks; excludes `nothing` and optionally appends `unknown` when calibration data contains it.
   - Fits feature scaling on training data and temperature scaling on validation data, then reports per-class test metrics and the evaluated class count.

6. **`src/benchmark.py`**
   - Loads available checkpoints locally (`tf.keras.models.load_model` and YOLOv5 `DetectMultiBackend`).
   - Runs warmup iterations followed by timed `batch=1` forward passes to report mean/median/p95 latency (ms) and FPS alongside accuracy/mAP and checkpoint sizes in `reports/benchmark.md`.

7. **`src/webcam_infer.py`**
   - Reuses `landmarks_to_normalized_box()` and `crop_square_from_norm_box()` from `scripts/prepare_dataset.py` so live CNN preprocessing matches training exactly.
   - In YOLO mode, runs `DetectMultiBackend` + `letterbox` + `non_max_suppression` + `scale_boxes` locally without `torch.hub` remote downloads.
   - Uses a `collections.deque(maxlen=smooth_window)` rolling majority vote (`RollingMajorityVote`) to reduce single-frame jitter, plus EMA-smoothed live FPS.
