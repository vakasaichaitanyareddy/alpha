"""Model 3 (Calibrated): Regularized ResNet-MLP with custom webcam calibration & temp scaling.

Features:
  - Optional `--calib data/landmarks/custom_calib.npz`:
      * Merges real webcam landmarks into training (upweighted 2x-3x via --calib-weight)
      * Keeps a strictly held-out real-world val/test subset separate from Kaggle test metrics
      * Uses the 28 detected-hand sign classes (excluding `nothing`) and appends
        an explicit `unknown` output if present in calibration data.
  - Post-hoc Temperature Scaling fitted on validation logits (saves `temperature` T into
    feature_meta.json) so live confidence percentages are well-calibrated.
  - Full metrics in metrics.json:
      * Top-1 Accuracy, Macro Precision, Macro Recall, Macro F1
      * ECE (Expected Calibration Error, before & after temperature scaling)
      * Per-class F1 & Top-10 confused pairs
      * Separate `custom_holdout_metrics` when --calib is supplied

ZERO external APIs or cloud inference calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from scripts.extract_landmarks import build_features_batch  # noqa: E402

LANDMARKS_DATA_DIR: Path = config.DATA_DIR / "landmarks"
LANDMARKS_MODEL_DIR: Path = config.MODELS_DIR / "landmarks"


def load_npz_split(path: Path, expected_sha: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing landmark dataset: {path}\nRun `python -m scripts.extract_landmarks` first."
        )
    data = np.load(path, allow_pickle=True)
    file_sha = str(data["classes_sha256"])
    if file_sha != expected_sha:
        raise ValueError(
            f"CRITICAL: Class-order SHA-256 drift in {path}!\n"
            f"  Expected: {expected_sha}\n"
            f"  Found   : {file_sha}"
        )
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    X_raw = data["X_raw"].astype(np.float32) if "X_raw" in data.files else X[:, :63].astype(np.float32)
    mode = str(data["feature_mode"]) if "feature_mode" in data.files else ("geo" if X.shape[1] > 63 else "raw63")
    return X, X_raw, y, mode


def load_calib_npz(
    path: Path,
    canonical_classes: List[str],
    expected_sha: str,
    expected_mode: str,
    val_frac: float,
    seed: int,
    exclude_labels: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load custom webcam calibration data and perform a deterministic stratified split."""
    if not path.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    data = np.load(path, allow_pickle=True)
    if str(data.get("classes_sha256", expected_sha)) != expected_sha:
        raise ValueError(f"CRITICAL: classes_sha256 mismatch in {path}")
    calib_mode = str(data["feature_mode"]) if "feature_mode" in data.files else expected_mode
    if calib_mode != expected_mode:
        raise ValueError(f"Calibration feature_mode '{calib_mode}' != dataset mode '{expected_mode}'")

    X_raw = data["X_raw"].astype(np.float32)
    label_names = [str(v) for v in data["label_names"]]
    if len(label_names) == 0:
        raise ValueError(f"Calibration file is empty: {path}")

    exclude_set = {lbl.strip() for lbl in (exclude_labels or []) if lbl.strip()}
    if exclude_set:
        keep_mask = [lbl not in exclude_set for lbl in label_names]
        dropped = len(label_names) - sum(keep_mask)
        X_raw = X_raw[keep_mask]
        label_names = [lbl for lbl, k in zip(label_names, keep_mask) if k]
        print(f"[CALIB]   Excluded labels {sorted(exclude_set)} (dropped {dropped} samples, remaining={len(label_names)})")
        if len(label_names) == 0:
            raise ValueError(f"All calibration samples were excluded by --calib-exclude-labels {sorted(exclude_set)}")

    # ``nothing`` means that no hand was detected. Landmark samples require a
    # detected hand, so it is not a learnable output for this classifier.
    model_classes = [name for name in canonical_classes if name.lower() != "nothing"]
    if any(lbl == "unknown" for lbl in label_names) and "unknown" not in model_classes:
        model_classes.append("unknown")  # Added after the 28 detected-hand sign classes.

    name_to_id = {c: i for i, c in enumerate(model_classes)}
    valid_idx = [i for i, lbl in enumerate(label_names) if lbl in name_to_id]
    if not valid_idx:
        raise ValueError(f"No valid class labels found in {path}")

    X_raw = X_raw[valid_idx]
    y_all = np.array([name_to_id[label_names[i]] for i in valid_idx], dtype=np.int64)

    # Stratified split per class so every recorded sign appears in both train & holdout.
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for cls_id in sorted(np.unique(y_all)):
        c_idx = np.where(y_all == cls_id)[0]
        rng.shuffle(c_idx)
        n_val = max(1, int(round(len(c_idx) * val_frac))) if len(c_idx) >= 4 else 0
        val_idx.extend(c_idx[:n_val].tolist())
        train_idx.extend(c_idx[n_val:].tolist())

    X_tr_raw = X_raw[train_idx]
    y_tr = y_all[train_idx]
    X_va_raw = X_raw[val_idx] if val_idx else np.zeros((0, 63), dtype=np.float32)
    y_va = y_all[val_idx] if val_idx else np.zeros((0,), dtype=np.int64)
    return X_tr_raw, y_tr, X_va_raw, y_va, model_classes


def _rotate_2d_batch(coords: np.ndarray, angles_rad: np.ndarray) -> np.ndarray:
    cos_a = np.cos(angles_rad)[:, None]
    sin_a = np.sin(angles_rad)[:, None]
    out = coords.copy()
    x, y = coords[:, :, 0], coords[:, :, 1]
    out[:, :, 0] = x * cos_a - y * sin_a
    out[:, :, 1] = x * sin_a + y * cos_a
    return out


def build_augmented_set(
    X_raw_63: np.ndarray,
    y_in: np.ndarray,
    sample_weights_in: np.ndarray,
    mode: str,
    seed: int,
    max_rot_deg: float = 18.0,
    jitter_std: float = 0.012,
    enable_mirror: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply 3D skeleton mirror/rotation/jitter augmentations and recompute exact features."""
    rng = np.random.default_rng(seed)
    base_3d = X_raw_63.reshape(-1, 21, 3).astype(np.float32)
    max_rad = np.deg2rad(max_rot_deg)

    coords_chunks = [base_3d]
    y_chunks = [y_in]
    w_chunks = [sample_weights_in]

    rot_angles = rng.uniform(-max_rad, max_rad, size=len(base_3d)).astype(np.float32)
    c_rot = _rotate_2d_batch(base_3d, rot_angles)
    c_rot += rng.normal(0.0, jitter_std, size=c_rot.shape).astype(np.float32)
    coords_chunks.append(c_rot)
    y_chunks.append(y_in)
    w_chunks.append(sample_weights_in)

    if enable_mirror:
        mir = base_3d.copy()
        mir[:, :, 0] *= -1.0

        c_mir = mir + rng.normal(0.0, jitter_std, size=mir.shape).astype(np.float32)
        coords_chunks.append(c_mir)
        y_chunks.append(y_in)
        w_chunks.append(sample_weights_in)

        rot_m = rng.uniform(-max_rad, max_rad, size=len(mir)).astype(np.float32)
        c_mir_rot = _rotate_2d_batch(mir, rot_m)
        c_mir_rot += rng.normal(0.0, jitter_std, size=c_mir_rot.shape).astype(np.float32)
        coords_chunks.append(c_mir_rot)
        y_chunks.append(y_in)
        w_chunks.append(sample_weights_in)

    all_3d = np.concatenate(coords_chunks, axis=0)
    all_y = np.concatenate(y_chunks, axis=0)
    all_w = np.concatenate(w_chunks, axis=0).astype(np.float32)

    all_3d -= all_3d[:, 0:1, :]
    max_d = np.max(np.linalg.norm(all_3d, axis=2), axis=1, keepdims=True)
    max_d = np.where(max_d > 1e-6, max_d, 1.0)
    all_3d /= max_d[:, :, None]

    X_aug = build_features_batch(all_3d, mode=mode)
    return X_aug, all_y, all_w


def build_resnet_mlp(input_dim: int, num_classes: int):
    """Regularized ResNet-MLP exposing a named 'logits' layer for exact temp scaling."""
    from tensorflow.keras import layers, models

    inputs = layers.Input(shape=(input_dim,), name="landmark_features")
    x = layers.Dense(256, use_bias=False, name="stem_fc")(inputs)
    x = layers.LayerNormalization(name="stem_ln")(x)
    x = layers.Activation("swish", name="stem_act")(x)
    x = layers.Dropout(0.30, name="stem_drop")(x)

    h = layers.LayerNormalization(name="res1_ln1")(x)
    h = layers.Dense(256, use_bias=False, name="res1_fc1")(h)
    h = layers.Activation("swish", name="res1_act1")(h)
    h = layers.Dropout(0.25, name="res1_drop")(h)
    h = layers.Dense(256, name="res1_fc2")(h)
    x = layers.Add(name="res1_add")([x, h])

    x = layers.LayerNormalization(name="head_ln")(x)
    x = layers.Dense(128, use_bias=False, name="head_fc")(x)
    x = layers.Activation("swish", name="head_act")(x)
    x = layers.Dropout(0.20, name="head_drop")(x)

    # Named logits layer allows exact post-hoc temperature scaling: softmax(logits / T).
    logits = layers.Dense(num_classes, activation=None, name="logits")(x)
    outputs = layers.Activation("softmax", name="class_probs")(logits)
    return models.Model(inputs=inputs, outputs=outputs, name="asl_landmark_resnet_mlp")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    return exp_v / np.sum(exp_v, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def fit_temperature(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Optimize scalar temperature T > 0 by minimizing validation NLL."""
    from scipy.optimize import minimize_scalar

    def nll(t: float) -> float:
        p = softmax_np(val_logits, temperature=t)
        p_true = np.clip(p[np.arange(len(y_val)), y_val], 1e-9, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x) if res.success else 1.0


def compute_balanced_weights(y: np.ndarray, multipliers: Optional[np.ndarray] = None) -> np.ndarray:
    unique_cls, counts = np.unique(y, return_counts=True)
    total = float(len(y))
    n_present = float(len(unique_cls))
    cls_w = {int(c): float(total / (n_present * float(cnt))) for c, cnt in zip(unique_cls, counts)}
    out = np.array([cls_w[int(lbl)] for lbl in y], dtype=np.float32)
    if multipliers is not None:
        out *= multipliers.astype(np.float32)
    return out


def extract_top_confused_pairs(cm: np.ndarray, classes: List[str], top_n: int = 10) -> List[dict]:
    pairs: List[dict] = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": classes[i], "pred": classes[j], "count": int(cm[i, j])})
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_n]


def evaluate_split(
    probs: np.ndarray,
    y_true: np.ndarray,
    classes: List[str],
) -> Tuple[dict, np.ndarray]:
    from sklearn.metrics import classification_report, confusion_matrix

    y_pred = np.argmax(probs, axis=1)
    present_labels = sorted(int(c) for c in np.unique(y_true))
    present_names = [classes[i] for i in present_labels]
    report = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    metrics = {
        "samples": int(len(y_true)),
        "classes_evaluated": len(present_labels),
        "accuracy": round(float(np.mean(y_pred == y_true)), 5),
        "macro_precision": round(float(report["macro avg"]["precision"]), 5),
        "macro_recall": round(float(report["macro avg"]["recall"]), 5),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 5),
        "ece": round(compute_ece(probs, y_true), 5),
        "per_class_f1": {name: round(float(report[name]["f1-score"]), 4) for name in present_names},
        "top_confused_pairs": extract_top_confused_pairs(cm, classes, top_n=10),
    }
    return metrics, cm


def save_training_curves(history_dict: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(epochs, history_dict.get("accuracy", []), label="Train Acc")
    axes[0].plot(epochs, history_dict.get("val_accuracy", []), label="Val Acc")
    axes[0].set_title("Model 3 (Calibrated ResNet-MLP) Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_dict.get("loss", []), label="Train Loss")
    axes[1].plot(epochs, history_dict.get("val_loss", []), label="Val Loss")
    axes[1].set_title("Model 3 (Calibrated ResNet-MLP) Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Categorical Crossentropy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, classes: List[str], out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Model 3 (Calibrated ResNet-MLP) — Test Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center", fontsize=6, color="white" if val > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train calibrated Model 3 (ResNet-MLP) with optional webcam calibration data.",
    )
    parser.add_argument("--data-dir", type=Path, default=LANDMARKS_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=LANDMARKS_MODEL_DIR)
    parser.add_argument("--calib", type=Path, default=None, help="Optional custom_calib.npz from scripts/collect_landmarks.py.")
    parser.add_argument("--no-calib", action="store_true", help="Force a clean 28-class landmark baseline run ignoring --calib.")
    parser.add_argument("--calib-exclude-labels", type=str, default="", help="Comma-separated calibration labels to exclude (e.g. 'A' or 'A,B').")
    parser.add_argument("--calib-weight", type=float, default=1.0, help="Sample weight multiplier for custom webcam landmarks (default: 1.0).")
    parser.add_argument("--calib-val-frac", type=float, default=0.25, help="Fraction of custom calib samples held out for validation/metrics.")
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--max-rot-deg", type=float, default=18.0)
    parser.add_argument("--jitter-std", type=float, default=0.012)
    parser.add_argument(
        "--mirror-augment",
        action="store_true",
        help="Enable horizontal landmark mirroring. This can change ASL sign labels; disabled by default.",
    )
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="cpu")
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    canonical_classes, canonical_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    print(f"[CLASSES] Loaded {len(canonical_classes)} canonical classes (sha256={canonical_sha[:12]}...)")

    _X_tr_orig, X_tr_raw, y_tr_orig, mode_tr = load_npz_split(args.data_dir / "train.npz", canonical_sha)
    X_val_kg, X_val_kg_raw, y_val_kg, mode_val = load_npz_split(args.data_dir / "val.npz", canonical_sha)
    X_test_kg, _X_test_kg_raw, y_test_kg, mode_test = load_npz_split(args.data_dir / "test.npz", canonical_sha)
    if not (mode_tr == mode_val == mode_test):
        raise ValueError(f"Feature mode mismatch across splits: {mode_tr}, {mode_val}, {mode_test}")

    # The landmark pipeline only sees detected hands. Represent no-hand as an
    # inference state instead of an impossible landmark class.
    model_classes = [name for name in canonical_classes if name.lower() != "nothing"]
    class_to_model_id = {name: idx for idx, name in enumerate(model_classes)}
    canonical_to_model_id = np.array(
        [class_to_model_id.get(name, -1) for name in canonical_classes], dtype=np.int64
    )
    if np.any(canonical_to_model_id < 0):
        excluded = [name for name in canonical_classes if name not in class_to_model_id]
        if excluded != ["nothing"]:
            raise ValueError(f"Unexpected excluded landmark classes: {excluded}")

    def remap_canonical_labels(labels: np.ndarray, split_name: str) -> np.ndarray:
        mapped = canonical_to_model_id[labels]
        if np.any(mapped < 0):
            bad = sorted(set(int(v) for v in labels[mapped < 0]))
            raise ValueError(
                f"{split_name} landmark data contains excluded class IDs {bad}; "
                "re-extract data or remove samples without hand landmarks."
            )
        return mapped

    y_tr_orig = remap_canonical_labels(y_tr_orig, "train")
    y_val_kg = remap_canonical_labels(y_val_kg, "val")
    y_test_kg = remap_canonical_labels(y_test_kg, "test")
    base_raw = X_tr_raw
    base_y = y_tr_orig
    base_mult = np.ones((len(y_tr_orig),), dtype=np.float32)

    X_calib_va: Optional[np.ndarray] = None
    y_calib_va: Optional[np.ndarray] = None
    calib_tr_count = 0
    excluded_labels = [s.strip() for s in args.calib_exclude_labels.split(",") if s.strip()]
    use_calib = (args.calib is not None) and (not args.no_calib)

    if args.no_calib and args.calib is not None:
        print("[CALIB]   --no-calib specified; running clean 28-class landmark baseline (ignoring --calib).")

    if use_calib:
        c_tr_raw, c_tr_y, c_va_raw, c_va_y, model_classes = load_calib_npz(
            args.calib,
            canonical_classes=canonical_classes,
            expected_sha=canonical_sha,
            expected_mode=mode_tr,
            val_frac=args.calib_val_frac,
            seed=args.seed,
            exclude_labels=excluded_labels,
        )
        calib_tr_count = len(c_tr_y)
        base_raw = np.concatenate([base_raw, c_tr_raw], axis=0)
        base_y = np.concatenate([base_y, c_tr_y], axis=0)
        base_mult = np.concatenate([base_mult, np.full((len(c_tr_y),), args.calib_weight, dtype=np.float32)], axis=0)
        if len(c_va_y) > 0:
            X_calib_va = build_features_batch(c_va_raw.reshape(-1, 21, 3), mode=mode_tr)
            y_calib_va = c_va_y
        n_calib_classes = int(len(np.unique(np.concatenate([c_tr_y, c_va_y]))))
        if n_calib_classes < 5:
            print(
                f"[WARNING] custom_calib.npz contains only {n_calib_classes} unique class(es) (< 5). "
                "Calibrating on too few classes can bias live predictions toward those classes; "
                "consider collecting more ASL letters plus 'unknown' for balanced adaptation."
            )
        print(
            f"[CALIB]   Merged {len(c_tr_y)} train + {len(c_va_y)} holdout samples "
            f"(classes={n_calib_classes}, weight={args.calib_weight}x, model_classes={len(model_classes)})"
        )

    num_classes = len(model_classes)
    X_train, y_train, aug_mult = build_augmented_set(
        X_raw_63=base_raw,
        y_in=base_y,
        sample_weights_in=base_mult,
        mode=mode_tr,
        seed=args.seed,
        max_rot_deg=args.max_rot_deg,
        jitter_std=args.jitter_std,
        enable_mirror=args.mirror_augment,
    )
    feature_dim = int(X_train.shape[1])
    sample_weights = compute_balanced_weights(y_train, multipliers=aug_mult)
    print(f"[AUGMENT] Expanded train set: {len(base_y)} -> {len(y_train)} samples (dim={feature_dim})")

    # Fit z-score scaler on training features only.
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    X_train_s = (X_train - mean) / std
    X_val_kg_s = (X_val_kg - mean) / std
    X_test_kg_s = (X_test_kg - mean) / std

    if X_calib_va is not None and y_calib_va is not None:
        X_calib_va_s = (X_calib_va - mean) / std
        X_val_fit_s = np.concatenate([X_val_kg_s, X_calib_va_s], axis=0)
        y_val_fit = np.concatenate([y_val_kg, y_calib_va], axis=0)
    else:
        X_calib_va_s = None
        X_val_fit_s = X_val_kg_s
        y_val_fit = y_val_kg

    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)

    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_fit_oh = tf.keras.utils.to_categorical(y_val_fit, num_classes=num_classes)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output_dir / "best_landmark_mlp.keras"
    meta_path = args.output_dir / "feature_meta.json"
    curves_path = args.output_dir / "training_curves.png"
    cm_path = args.output_dir / "confusion_matrix.png"
    metrics_path = args.output_dir / "metrics.json"

    model = build_resnet_mlp(input_dim=feature_dim, num_classes=num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=args.weight_decay),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing),
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=max(3, args.patience // 2),
            min_lr=1e-5,
            verbose=0,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        X_train_s,
        y_train_oh,
        sample_weight=sample_weights,
        validation_data=(X_val_fit_s, y_val_fit_oh),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    train_seconds = time.perf_counter() - t0

    best_model = tf.keras.models.load_model(best_model_path) if best_model_path.exists() else model

    # Post-hoc temperature scaling on validation logits.
    logits_model = tf.keras.Model(inputs=best_model.input, outputs=best_model.get_layer("logits").output)
    val_logits = logits_model.predict(X_val_fit_s, verbose=0)
    val_ece_before = compute_ece(softmax_np(val_logits, 1.0), y_val_fit)
    temperature = fit_temperature(val_logits, y_val_fit)
    val_ece_after = compute_ece(softmax_np(val_logits, temperature), y_val_fit)
    print(f"[TEMP] Fitted temperature T={temperature:.4f} | val ECE: {val_ece_before:.5f} -> {val_ece_after:.5f}")

    # Evaluate Kaggle test split (calibrated probs).
    test_logits_kg = logits_model.predict(X_test_kg_s, verbose=0)
    test_probs_kg = softmax_np(test_logits_kg, temperature)
    kg_metrics, cm_kg = evaluate_split(test_probs_kg, y_test_kg, model_classes)

    # Evaluate held-out custom webcam split separately (if supplied).
    custom_holdout_metrics: Optional[dict] = None
    if X_calib_va_s is not None and y_calib_va is not None and len(y_calib_va) > 0:
        c_logits = logits_model.predict(X_calib_va_s, verbose=0)
        c_probs = softmax_np(c_logits, temperature)
        custom_holdout_metrics, _ = evaluate_split(c_probs, y_calib_va, model_classes)

    feature_meta = {
        "feature_mode": mode_tr,
        "feature_dim": feature_dim,
        "classes_sha256": canonical_sha,
        "canonical_num_classes": len(canonical_classes),
        "model_num_classes": num_classes,
        "has_unknown_class": "unknown" in model_classes,
        "model_classes": model_classes,
        "temperature": round(temperature, 5),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "normalization": "wrist_centered_unit_radius_plus_geo_zscore_temp_scaled",
    }
    meta_path.write_text(json.dumps(feature_meta, indent=2) + "\n", encoding="utf-8")

    save_training_curves(history.history, curves_path)
    save_confusion_matrix(cm_kg, model_classes, cm_path)

    # Preserve previous run metrics (e.g. calibrated 30-class) for side-by-side comparison.
    prev_summary: Optional[dict] = None
    if metrics_path.exists():
        try:
            prev_raw = json.loads(metrics_path.read_text(encoding="utf-8"))
            prev_summary = {
                "model_name": prev_raw.get("model_name"),
                "timestamp_utc": prev_raw.get("timestamp_utc"),
                "num_classes": prev_raw.get("num_classes"),
                "has_unknown_class": prev_raw.get("has_unknown_class"),
                "calib_path": prev_raw.get("calib_path"),
                "calib_train_samples": prev_raw.get("calib_train_samples"),
                "calib_weight": prev_raw.get("calib_weight"),
                "temperature": prev_raw.get("temperature"),
                "val_ece_before_temp": prev_raw.get("val_ece_before_temp"),
                "val_ece_after_temp": prev_raw.get("val_ece_after_temp"),
                "test_accuracy": prev_raw.get("test_accuracy"),
                "macro_precision": prev_raw.get("macro_precision"),
                "macro_recall": prev_raw.get("macro_recall"),
                "macro_f1": prev_raw.get("macro_f1"),
                "test_ece": prev_raw.get("test_ece"),
                "custom_holdout_metrics": prev_raw.get("custom_holdout_metrics"),
            }
        except Exception:
            prev_summary = None

    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    metrics = {
        "model_name": "landmark_resnet_mlp_calibrated" if use_calib else "landmark_resnet_mlp_baseline_28",
        "no_hand_behavior": "reported_as_no_hand_by_inference; no nothing output class",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device.upper(),
        "feature_mode": mode_tr,
        "feature_dim": feature_dim,
        "calib_path": str(args.calib.resolve()) if use_calib and args.calib else None,
        "calib_excluded_labels": excluded_labels if use_calib else [],
        "calib_train_samples": calib_tr_count,
        "calib_weight": args.calib_weight if use_calib else None,
        "has_unknown_class": "unknown" in model_classes,
        "temperature": round(temperature, 5),
        "val_ece_before_temp": round(val_ece_before, 5),
        "val_ece_after_temp": round(val_ece_after, 5),
        "training_seconds": round(train_seconds, 2),
        "epochs_ran": len(history.history["loss"]),
        "num_parameters": int(best_model.count_params()),
        "model_size_mb": round(model_size_mb, 3),
        "model_path": str(best_model_path.resolve()),
        "feature_meta_path": str(meta_path.resolve()),
        "classes_sha256": canonical_sha,
        "num_classes": num_classes,
        "classes": model_classes,
        # Top-level Kaggle test metrics for easy compatibility
        "test_accuracy": kg_metrics["accuracy"],
        "macro_precision": kg_metrics["macro_precision"],
        "macro_recall": kg_metrics["macro_recall"],
        "macro_f1": kg_metrics["macro_f1"],
        "test_ece": kg_metrics["ece"],
        "per_class_f1": kg_metrics["per_class_f1"],
        "top_confused_pairs": kg_metrics["top_confused_pairs"],
        "kaggle_test_metrics": kg_metrics,
        "custom_holdout_metrics": custom_holdout_metrics,
        "comparison_with_previous": prev_summary,
        "artifacts": {
            "weights": str(best_model_path.resolve()),
            "feature_meta": str(meta_path.resolve()),
            "training_curves": str(curves_path.resolve()),
            "confusion_matrix": str(cm_path.resolve()),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 68)
    print("Landmark ResNet-MLP training complete.")
    print(f"  Weights / Meta   : {best_model_path} ({model_size_mb:.3f} MB), T={temperature:.4f}")
    print(f"  Kaggle Test      : Acc={kg_metrics['accuracy']:.4f} | P={kg_metrics['macro_precision']:.4f} | R={kg_metrics['macro_recall']:.4f} | F1={kg_metrics['macro_f1']:.4f} | ECE={kg_metrics['ece']:.4f}")
    if custom_holdout_metrics:
        cm_h = custom_holdout_metrics
        print(f"  Custom Holdout   : Acc={cm_h['accuracy']:.4f} | P={cm_h['macro_precision']:.4f} | R={cm_h['macro_recall']:.4f} | F1={cm_h['macro_f1']:.4f} | ECE={cm_h['ece']:.4f} ({cm_h['samples']} samples)")
    print("  Top-5 confused   :", kg_metrics["top_confused_pairs"][:5])
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
