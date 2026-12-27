"""Model 1: Train a local TensorFlow/Keras CNN on MediaPipe 128x128 hand crops.

Outputs saved to --output-dir (default: models/cnn/):
  - best_cnn.keras       (best checkpoint by val_accuracy)
  - training_curves.png  (train/val accuracy and loss curves)
  - confusion_matrix.png (test-set confusion matrix using canonical class order)
  - metrics.json         (test accuracy, loss, macro P/R/F1, model size, classes sha256)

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
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Model 1 (TensorFlow/Keras CNN) on ASL MediaPipe hand crops.",
    )
    parser.add_argument("--data-dir", type=Path, default=config.CNN_DATA_DIR)
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--output-dir", type=Path, default=config.CNN_MODEL_DIR)
    parser.add_argument("--img-size", type=int, default=config.IMG_SIZE)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6, help="EarlyStopping patience on val_loss.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "gpu"),
        default="auto",
        help="Force CPU or GPU if available (default: auto).",
    )
    parser.add_argument(
        "--hflip",
        action="store_true",
        help="Enable random horizontal flip augmentation (disabled by default to preserve ASL handedness).",
    )
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def build_cnn_model(
    img_size: int,
    num_classes: int,
    enable_hflip: bool = False,
):
    """Build a compact BatchNorm + Dropout CNN with built-in augmentation & rescaling.

    Tensor shape walkthrough (B = batch size, H = W = 128, C = num_classes):
      Input image      : (B, 128, 128, 3)   float32 RGB in [0, 255]
      Augment + Rescale: (B, 128, 128, 3)   float32 RGB in [0, 1]
      Block 1 (32)     : (B,  64,  64, 32)
      Block 2 (64)     : (B,  32,  32, 64)
      Block 3 (128)    : (B,  16,  16, 128)
      Block 4 (256)    : (B,   8,   8, 256)
      GlobalAvgPool2D  : (B, 256)
      Dense head       : (B, 256) -> (B, num_classes) softmax probabilities
    """
    from tensorflow.keras import layers, models

    aug_layers = [
        layers.RandomRotation(0.06, name="aug_rotate"),
        layers.RandomZoom(0.10, name="aug_zoom"),
        layers.RandomTranslation(0.06, 0.06, name="aug_translate"),
        layers.RandomContrast(0.15, name="aug_contrast"),
    ]
    if enable_hflip:
        # Optional: mirroring can swap left/right hand orientation for asymmetric signs.
        aug_layers.insert(0, layers.RandomFlip("horizontal", name="aug_hflip"))

    data_augmentation = models.Sequential(aug_layers, name="data_augmentation")

    def conv_block(x, filters: int, drop_rate: float, name: str):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv1")(x)
        x = layers.BatchNormalization(name=f"{name}_bn1")(x)
        x = layers.Activation("relu", name=f"{name}_relu1")(x)

        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv2")(x)
        x = layers.BatchNormalization(name=f"{name}_bn2")(x)
        x = layers.Activation("relu", name=f"{name}_relu2")(x)

        x = layers.MaxPooling2D(pool_size=2, name=f"{name}_pool")(x)
        x = layers.Dropout(drop_rate, name=f"{name}_drop")(x)
        return x

    inputs = layers.Input(shape=(img_size, img_size, 3), name="rgb_input")
    x = data_augmentation(inputs)
    # Rescaling inside the saved graph keeps train/benchmark/webcam preprocessing identical.
    x = layers.Rescaling(1.0 / 255.0, name="rescale_0_1")(x)

    x = conv_block(x, 32, drop_rate=0.10, name="block1")   # -> (B, 64, 64, 32)
    x = conv_block(x, 64, drop_rate=0.15, name="block2")   # -> (B, 32, 32, 64)
    x = conv_block(x, 128, drop_rate=0.20, name="block3")  # -> (B, 16, 16, 128)
    x = conv_block(x, 256, drop_rate=0.25, name="block4")  # -> (B,  8,  8, 256)

    x = layers.GlobalAveragePooling2D(name="gap")(x)       # -> (B, 256)
    x = layers.Dense(256, use_bias=False, name="fc1")(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.Activation("relu", name="fc1_relu")(x)
    x = layers.Dropout(0.40, name="fc1_drop")(x)

    # Column i of this softmax vector corresponds strictly to canonical classes[i].
    outputs = layers.Dense(num_classes, activation="softmax", name="class_probs")(x)
    return models.Model(inputs=inputs, outputs=outputs, name="asl_mediapipe_cnn")


def load_split_datasets(
    data_dir: Path,
    classes: List[str],
    img_size: int,
    batch_size: int,
    seed: int,
) -> Tuple[object, object, object]:
    """Load train/val/test datasets using the EXACT canonical class order.

    Passing `class_names=classes` explicitly guarantees Keras maps folder names
    to the same integer indices as classes.json, classes.txt, and YOLOv5 data.yaml
    (even if a small smoke-test split were ever missing a class directory).
    """
    import tensorflow as tf

    def _make_ds(split: str, shuffle: bool):
        split_dir = data_dir / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing CNN split directory: {split_dir}")
        ds = tf.keras.utils.image_dataset_from_directory(
            split_dir,
            labels="inferred",
            label_mode="int",
            class_names=classes,  # Locked to canonical order — never drift!
            color_mode="rgb",
            batch_size=batch_size,
            image_size=(img_size, img_size),
            shuffle=shuffle,
            seed=seed,
        )
        return ds.prefetch(tf.data.AUTOTUNE)

    return _make_ds("train", shuffle=True), _make_ds("val", shuffle=False), _make_ds("test", shuffle=False)


def save_training_curves(history_dict: dict, out_path: Path) -> None:
    """Save side-by-side accuracy and loss plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(epochs, history_dict.get("accuracy", []), label="Train Acc")
    axes[0].plot(epochs, history_dict.get("val_accuracy", []), label="Val Acc")
    axes[0].set_title("Model 1 (CNN) Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history_dict.get("loss", []), label="Train Loss")
    axes[1].plot(epochs, history_dict.get("val_loss", []), label="Val Loss")
    axes[1].set_title("Model 1 (CNN) Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Crossentropy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix(
    y_true,
    y_pred,
    classes: List[str],
    out_path: Path,
) -> None:
    """Plot and save confusion matrix ordered by canonical class indices."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title("Model 1 (CNN) — Test Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)

    # Annotate counts for quick visual error inspection.
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if val > thresh else "black",
                )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    # Must set CUDA_VISIBLE_DEVICES before importing TensorFlow when forcing CPU.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    classes, classes_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    print(f"[CLASSES] Loaded {len(classes)} canonical classes (sha256={classes_sha[:12]}...)")

    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report

    tf.keras.utils.set_random_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    if args.device == "gpu" and not gpus:
        raise RuntimeError("--device gpu requested, but TensorFlow detected 0 GPUs.")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    device_label = f"GPU ({gpus[0].name})" if gpus and args.device != "cpu" else "CPU"
    print(f"[DEVICE] Using {device_label}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = args.output_dir / "best_cnn.keras"
    curves_path = args.output_dir / "training_curves.png"
    cm_path = args.output_dir / "confusion_matrix.png"
    metrics_path = args.output_dir / "metrics.json"

    train_ds, val_ds, test_ds = load_split_datasets(
        data_dir=args.data_dir,
        classes=classes,
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    model = build_cnn_model(
        img_size=args.img_size,
        num_classes=len(classes),
        enable_hflip=args.hflip,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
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
            patience=max(2, args.patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )
    train_seconds = time.perf_counter() - t0

    # Reload best val_accuracy checkpoint for final unbiased test evaluation.
    if best_model_path.exists():
        best_model = tf.keras.models.load_model(best_model_path)
    else:
        best_model = model
        best_model.save(best_model_path)

    test_loss, test_acc = best_model.evaluate(test_ds, verbose=1)

    y_true_chunks = []
    y_pred_chunks = []
    for batch_images, batch_labels in test_ds:
        # batch_images: (B, 128, 128, 3), probs: (B, num_classes)
        probs = best_model.predict(batch_images, verbose=0)
        y_true_chunks.append(batch_labels.numpy())
        y_pred_chunks.append(np.argmax(probs, axis=1))

    y_true = np.concatenate(y_true_chunks, axis=0)
    y_pred = np.concatenate(y_pred_chunks, axis=0)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    save_training_curves(history.history, curves_path)
    save_confusion_matrix(y_true, y_pred, classes, cm_path)

    model_size_mb = best_model_path.stat().st_size / (1024 * 1024)
    metrics = {
        "model_name": "cnn_keras",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": device_label,
        "img_size": args.img_size,
        "epochs_requested": args.epochs,
        "epochs_ran": len(history.history["loss"]),
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "hflip_enabled": args.hflip,
        "training_seconds": round(train_seconds, 2),
        "num_parameters": int(best_model.count_params()),
        "model_path": str(best_model_path.resolve()),
        "model_size_mb": round(model_size_mb, 3),
        "test_samples": int(len(y_true)),
        "test_loss": round(float(test_loss), 5),
        "test_accuracy": round(float(test_acc), 5),
        "macro_precision": round(float(report_dict["macro avg"]["precision"]), 5),
        "macro_recall": round(float(report_dict["macro avg"]["recall"]), 5),
        "macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 5),
        "best_val_accuracy": round(float(max(history.history.get("val_accuracy", [0.0]))), 5),
        "classes_sha256": classes_sha,
        "num_classes": len(classes),
        "classes": classes,
        "artifacts": {
            "weights": str(best_model_path.resolve()),
            "training_curves": str(curves_path.resolve()),
            "confusion_matrix": str(cm_path.resolve()),
        },
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 68)
    print("Model 1 (CNN) training & evaluation complete.")
    print(f"  Best weights     : {best_model_path} ({model_size_mb:.2f} MB)")
    print(f"  Test accuracy    : {test_acc:.4f} | Test loss: {test_loss:.4f}")
    print(f"  Macro P / R / F1 : {metrics['macro_precision']:.4f} / {metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}")
    print(f"  Plots saved      : {curves_path}, {cm_path}")
    print(f"  Metrics saved    : {metrics_path}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
