"""Centralized configuration, class-alignment helpers, and preflight check.

All paths are anchored to PROJECT_ROOT (the directory containing this file),
so moving the project to an external drive, Google Drive, or Colab only
requires overriding CLI flags or keeping the same relative folder layout.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project root & reproducible defaults
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

SEED: int = 42
SPLITS: Tuple[float, float, float] = (0.8, 0.1, 0.1)  # (train, val, test)
IMG_SIZE: int = 128          # Model 1 (CNN) input spatial size: (H, W) = (128, 128)
YOLO_IMG_SIZE: int = 416     # Model 2 (YOLOv5) input size (multiple of 32)
CROP_MARGIN: float = 0.18    # 18% padding around MediaPipe hand bounding box
MIN_DET_CONF: float = 0.5    # Default MediaPipe Hands detection confidence

# ---------------------------------------------------------------------------
# Dataset, artifact, model, and cache paths
# ---------------------------------------------------------------------------
ARCHIVE_PATH: Path = PROJECT_ROOT / "archive.zip"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_EXTRACT_DIR: Path = DATA_DIR / "raw"
DEFAULT_RAW_DIR: Path = RAW_EXTRACT_DIR / "asl_alphabet_train" / "asl_alphabet_train"

# Canonical class mapping shared identically by CNN and YOLOv5.
CLASSES_JSON: Path = DATA_DIR / "classes.json"
CLASSES_TXT: Path = DATA_DIR / "classes.txt"
PREPARE_REPORT_JSON: Path = DATA_DIR / "prepare_report.json"

CNN_DATA_DIR: Path = DATA_DIR / "cnn"
YOLO_DATA_DIR: Path = DATA_DIR / "yolo"
YOLO_DATA_YAML: Path = YOLO_DATA_DIR / "data.yaml"

MODELS_DIR: Path = PROJECT_ROOT / "models"
CNN_MODEL_DIR: Path = MODELS_DIR / "cnn"
CNN_BEST_MODEL: Path = CNN_MODEL_DIR / "best_cnn.keras"
CNN_METRICS_JSON: Path = CNN_MODEL_DIR / "metrics.json"

LANDMARKS_MODEL_DIR: Path = MODELS_DIR / "landmarks"
LANDMARKS_BEST_MODEL: Path = LANDMARKS_MODEL_DIR / "full_28" / "best_landmark_mlp.keras"
LANDMARKS_FEATURE_META: Path = LANDMARKS_BEST_MODEL.parent / "feature_meta.json"
LANDMARKS_METRICS_JSON: Path = LANDMARKS_BEST_MODEL.parent / "metrics.json"
LANDMARKS_TEST_NPZ: Path = DATA_DIR / "landmarks" / "full" / "test.npz"

YOLO_MODEL_DIR: Path = MODELS_DIR / "yolo"
YOLO_BEST_MODEL: Path = YOLO_MODEL_DIR / "best.pt"
YOLO_METRICS_JSON: Path = YOLO_MODEL_DIR / "metrics.json"

DEFAULT_YOLOV5_DIR: Path = PROJECT_ROOT / "yolov5"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
BENCHMARK_MD: Path = REPORTS_DIR / "benchmark.md"

# Keep pip / matplotlib / torch / keras / temp caches inside PROJECT_ROOT
# instead of filling C:\ on Windows.
CACHE_DIR: Path = PROJECT_ROOT / ".cache"

SUPPORTED_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def configure_local_caches(cache_dir: Path = CACHE_DIR) -> Dict[str, str]:
    """Direct ML library caches and temp files into a local project folder."""
    cache_dir = Path(cache_dir).resolve()
    mapping = {
        "PIP_CACHE_DIR": cache_dir / "pip",
        "MPLCONFIGDIR": cache_dir / "matplotlib",
        "TORCH_HOME": cache_dir / "torch",
        "KERAS_HOME": cache_dir / "keras",
        "YOLO_CONFIG_DIR": cache_dir / "ultralytics",
        "TEMP": cache_dir / "tmp",
        "TMP": cache_dir / "tmp",
        # Disable cloud/experiment-tracking telemetry in third-party trainers.
        "WANDB_MODE": "disabled",
        "COMET_MODE": "disabled",
        "CLEARML_OFF": "1",
        "TF_ENABLE_ONEDNN_OPTS": "0",
    }
    applied: Dict[str, str] = {}
    for key, value in mapping.items():
        if isinstance(value, Path):
            value.mkdir(parents=True, exist_ok=True)
            val_str = str(value)
        else:
            val_str = value
        os.environ.setdefault(key, val_str)
        applied[key] = os.environ[key]
    return applied


def compute_classes_sha256(classes: List[str]) -> str:
    """Return a stable SHA-256 fingerprint for an ordered class list.

    Classifier and detector artifacts record this fingerprint so benchmark.py
    and webcam_infer.py can immediately detect canonical class-order drift.
    """
    payload = ("\n".join(classes) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_canonical_classes(
    classes_json: Path = CLASSES_JSON,
    classes_txt: Path = CLASSES_TXT,
) -> Tuple[List[str], str]:
    """Load and cross-verify the shared canonical class ordering.

    Why this matters:
    CNN and landmark classifiers output vectors whose column i maps to their
    declared classes[i]. YOLO writes integer class_id in every .txt label and
    indexes data.yaml['names'][class_id]. A fingerprint mismatch can silently
    map predictions to the wrong letter.
    """
    classes_json = Path(classes_json)
    classes_txt = Path(classes_txt)

    if not classes_json.exists() or not classes_txt.exists():
        raise FileNotFoundError(
            f"Canonical class files missing.\n"
            f"  Expected: {classes_json}\n"
            f"  Expected: {classes_txt}\n"
            f"Run scripts/prepare_dataset.py first."
        )

    with classes_json.open("r", encoding="utf-8") as f:
        json_data = json.load(f)

    json_classes: List[str] = list(json_data["classes"])
    txt_classes: List[str] = [
        line.strip()
        for line in classes_txt.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if json_classes != txt_classes:
        raise ValueError(
            "CRITICAL: Class-order drift detected between classes.json and classes.txt!\n"
            f"  classes.json ({len(json_classes)}): {json_classes[:5]}...\n"
            f"  classes.txt  ({len(txt_classes)}): {txt_classes[:5]}..."
        )

    # Verify internal dict mappings inside classes.json.
    for idx, name in enumerate(json_classes):
        if json_data.get("name_to_id", {}).get(name) != idx:
            raise ValueError(f"name_to_id mismatch in {classes_json} for class '{name}'")
        if json_data.get("id_to_name", {}).get(str(idx)) != name:
            raise ValueError(f"id_to_name mismatch in {classes_json} for index {idx}")

    return json_classes, compute_classes_sha256(json_classes)


def run_preflight() -> int:
    """Verify isolated venv, package versions, and local hardware backends."""
    print("=" * 68)
    print("ASL Alphabet Recognition — Local Environment Preflight Check")
    print("=" * 68)
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"Project root      : {PROJECT_ROOT}")

    in_venv = sys.prefix != sys.base_prefix
    venv_status = "YES" if in_venv else r"NO (recommended: activate E:\alpha\.venv)"
    print(f"Inside venv       : {venv_status}")
    print(f"Local cache dir   : {CACHE_DIR}")
    print()

    packages = [
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("mediapipe", "mediapipe"),
        ("tensorflow", "tensorflow"),
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("pandas", "pandas"),
        ("matplotlib", "matplotlib"),
        ("PIL", "Pillow"),
        ("sklearn", "scikit-learn"),
        ("yaml", "PyYAML"),
    ]

    versions: Dict[str, str] = {}
    missing: List[str] = []
    for mod_name, pip_name in packages:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "unknown")
            versions[mod_name] = ver
            print(f"  [OK]      {pip_name:<16} {ver}")
        except Exception as exc:
            missing.append(pip_name)
            print(f"  [MISSING] {pip_name:<16} ({type(exc).__name__}: {exc})")

    print()
    warnings: List[str] = []

    # Check NumPy 2.x hazard for TF/MediaPipe/torch 2.2.x.
    np_ver = versions.get("numpy", "")
    if np_ver.startswith("2."):
        warnings.append(
            f"numpy {np_ver} detected. torch 2.2.2 / mediapipe 0.10.21 / tf 2.16.x "
            "expect numpy<2.0 (recommended: numpy==1.26.4)."
        )

    # Check known torch/torchvision pairing mismatch.
    torch_ver = versions.get("torch", "")
    tv_ver = versions.get("torchvision", "")
    if torch_ver.startswith("2.2.") and tv_ver and not tv_ver.startswith("0.17."):
        warnings.append(
            f"Incompatible PyTorch pairing: torch=={torch_ver} with torchvision=={tv_ver}. "
            "Use torchvision==0.17.2 with torch==2.2.2 inside .venv."
        )

    # Check MediaPipe legacy Hands API used by prepare_dataset.py and webcam_infer.py.
    if "mediapipe" in versions:
        try:
            import mediapipe as mp  # type: ignore

            has_hands = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
            print(f"MediaPipe mp.solutions.hands : {'OK' if has_hands else 'MISSING'}")
            if not has_hands:
                warnings.append(
                    "mediapipe lacks mp.solutions.hands. Pin mediapipe==0.10.21 inside .venv."
                )
        except Exception as exc:
            warnings.append(f"MediaPipe check failed: {exc}")

    # Check hardware acceleration.
    if "tensorflow" in versions:
        try:
            import tensorflow as tf  # type: ignore

            gpus = tf.config.list_physical_devices("GPU")
            print(f"TensorFlow GPUs              : {len(gpus)} ({[g.name for g in gpus]})")
        except Exception as exc:
            warnings.append(f"TensorFlow GPU query failed: {exc}")

    if "torch" in versions:
        try:
            import torch  # type: ignore

            cuda_ok = torch.cuda.is_available()
            dev_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
            print(f"PyTorch CUDA available       : {cuda_ok} ({dev_name})")
        except Exception as exc:
            warnings.append(f"PyTorch CUDA query failed: {exc}")

    print()
    print(f"archive.zip present          : {ARCHIVE_PATH.exists()} ({ARCHIVE_PATH})")
    print(f"Default raw dir present      : {DEFAULT_RAW_DIR.exists()} ({DEFAULT_RAW_DIR})")
    print(f"Local YOLOv5 clone present   : {DEFAULT_YOLOV5_DIR.exists()} ({DEFAULT_YOLOV5_DIR})")

    if warnings:
        print("\nWARNINGS:")
        for w in warnings:
            print(f"  - {w}")

    if missing:
        print(f"\nMissing packages ({len(missing)}): {', '.join(missing)}")
        return 1

    print("\nPreflight completed successfully.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Project config inspection & preflight check.")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Check Python isolation, installed package versions, and GPU/CPU backends.",
    )
    parser.add_argument(
        "--init-caches",
        action="store_true",
        help="Create local cache directories inside E:\\alpha\\.cache.",
    )
    args = parser.parse_args()

    if args.init_caches:
        applied = configure_local_caches()
        print("Local cache environment initialized:")
        for k, v in applied.items():
            print(f"  {k}={v}")

    if args.preflight:
        return run_preflight()

    if not args.init_caches:
        print(f"PROJECT_ROOT     = {PROJECT_ROOT}")
        print(f"DEFAULT_RAW_DIR  = {DEFAULT_RAW_DIR}")
        print(f"CLASSES_JSON     = {CLASSES_JSON}")
        print(f"CLASSES_TXT      = {CLASSES_TXT}")
        print(f"CNN_DATA_DIR     = {CNN_DATA_DIR}")
        print(f"YOLO_DATA_YAML   = {YOLO_DATA_YAML}")
        print(f"DEFAULT_YOLOV5   = {DEFAULT_YOLOV5_DIR}")
        print(f"IMG_SIZE         = {IMG_SIZE}, YOLO_IMG_SIZE = {YOLO_IMG_SIZE}, CROP_MARGIN = {CROP_MARGIN}")
        print(f"SEED             = {SEED}, SPLITS = {SPLITS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
