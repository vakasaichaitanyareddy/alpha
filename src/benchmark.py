"""Local latency and quality benchmark for the ASL recognition models.

Measures and compares:
  - Test accuracy / macro F1 (CNN) vs precision / recall / mAP@0.5 / mAP@0.5:0.95 (YOLOv5)
  - Checkpoint file size (MB)
  - Live single-image (batch=1) inference latency: mean, median, p95 (ms)
  - Throughput (FPS = 1000 / mean_latency_ms)
  - Canonical class-order SHA-256 verification across available models

Writes a clean Markdown report to reports/benchmark.md.
ZERO external APIs or network calls.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from src.landmark_runtime import build_compiled_landmark_inference  # noqa: E402


def _load_json_if_exists(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _latency_stats(times_ms: List[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _sample_images(root_dir: Path, max_count: int) -> List[Path]:
    if not root_dir.exists():
        return []
    found = sorted(
        p for p in root_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTS
    )
    return found[:max_count]


def benchmark_cnn(
    weights_path: Path,
    test_dir: Path,
    img_size: int,
    warmup: int,
    runs: int,
    device: str,
) -> Optional[Dict[str, float]]:
    """Measure batch=1 forward-pass latency of Keras CNN on local RGB tensors."""
    if not weights_path.exists():
        return None

    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import cv2
    import tensorflow as tf

    model = tf.keras.models.load_model(weights_path)

    img_paths = _sample_images(test_dir, max(warmup + runs, 1))
    inputs: List[np.ndarray] = []
    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
        # Shape: (1, img_size, img_size, 3) float32 in [0, 255] (model rescales internally).
        inputs.append(np.expand_dims(rgb.astype(np.float32), axis=0))

    if not inputs:
        rng = np.random.default_rng(config.SEED)
        inputs = [rng.uniform(0, 255, size=(1, img_size, img_size, 3)).astype(np.float32)]

    # Warmup passes stabilize TF graph tracing / GPU kernels.
    for i in range(warmup):
        _ = model(inputs[i % len(inputs)], training=False)

    times_ms: List[float] = []
    for i in range(runs):
        x = inputs[i % len(inputs)]
        t0 = time.perf_counter()
        _ = model(x, training=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = _latency_stats(times_ms)
    stats["runs"] = runs
    stats["real_samples"] = len(img_paths)
    return stats


def benchmark_yolo(
    weights_path: Path,
    yolov5_dir: Path,
    test_dir: Path,
    img_size: int,
    warmup: int,
    runs: int,
    device: str,
) -> Optional[Dict[str, float]]:
    """Measure batch=1 forward-pass latency of local YOLOv5 best.pt (zero network calls)."""
    if not weights_path.exists():
        return None
    yolov5_dir = yolov5_dir.resolve()
    if not (yolov5_dir / "models" / "common.py").exists():
        print(f"[SKIP] YOLOv5 latency timing skipped — local clone not found at {yolov5_dir}")
        return None

    import cv2
    import torch

    if str(yolov5_dir) not in sys.path:
        sys.path.insert(0, str(yolov5_dir))

    from models.common import DetectMultiBackend  # type: ignore
    from utils.augmentations import letterbox  # type: ignore
    from utils.torch_utils import select_device  # type: ignore

    pt_device = select_device("" if device == "auto" else device)
    model = DetectMultiBackend(str(weights_path), device=pt_device, fp16=False)
    stride = int(model.stride)

    img_paths = _sample_images(test_dir, max(warmup + runs, 1))
    tensors: List[torch.Tensor] = []
    for p in img_paths:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        im = letterbox(bgr, img_size, stride=stride, auto=True)[0]
        # HWC BGR -> CHW RGB normalized to [0.0, 1.0] -> batch (1, 3, H, W).
        im = im.transpose((2, 0, 1))[::-1]
        im = np.ascontiguousarray(im)
        t = torch.from_numpy(im).to(pt_device).float() / 255.0
        tensors.append(t.unsqueeze(0))

    if not tensors:
        tensors = [torch.rand((1, 3, img_size, img_size), device=pt_device, dtype=torch.float32)]

    with torch.no_grad():
        for i in range(warmup):
            _ = model(tensors[i % len(tensors)])
        if pt_device.type == "cuda":
            torch.cuda.synchronize()

        times_ms: List[float] = []
        for i in range(runs):
            x = tensors[i % len(tensors)]
            t0 = time.perf_counter()
            _ = model(x)
            if pt_device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = _latency_stats(times_ms)
    stats["runs"] = runs
    stats["real_samples"] = len(img_paths)
    return stats


def benchmark_landmarks(
    weights_path: Path,
    meta_path: Path,
    test_npz: Path,
    canonical_classes: List[str],
    warmup: int,
    runs: int,
    device: str,
) -> Optional[Dict[str, float]]:
    """Measure the landmark MLP on real held-out feature vectors."""
    if not weights_path.exists() or not meta_path.exists() or not test_npz.exists():
        print("[SKIP] Landmark timing skipped — checkpoint, metadata, or test.npz missing")
        return None
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    import tensorflow as tf

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(test_npz, allow_pickle=True) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)
        data_sha = str(data["classes_sha256"])
    if data_sha != meta.get("classes_sha256"):
        raise ValueError("Landmark test data and feature metadata class fingerprints differ")
    if X.ndim != 2 or X.shape[1] != int(meta["feature_dim"]):
        raise ValueError("Landmark test feature shape does not match feature_meta.json")
    model_classes = list(meta.get("model_classes", []))
    expected_model_classes = [name for name in canonical_classes if name in model_classes]
    if model_classes != expected_model_classes:
        raise ValueError("Landmark model class order differs from canonical class order")
    valid_ids = [i for i, name in enumerate(canonical_classes) if name in model_classes]
    keep = np.isin(y, valid_ids)
    X = X[keep]
    if len(X) == 0:
        raise ValueError("Landmark test split has no detected-hand samples")
    mean = np.asarray(meta["mean"], dtype=np.float32)
    std = np.asarray(meta["std"], dtype=np.float32)
    X = (X - mean) / np.where(std < 1e-6, 1.0, std)

    model = tf.keras.models.load_model(weights_path)
    infer_model, _uses_logits = build_compiled_landmark_inference(model, X.shape[1])

    sample = X[: min(len(X), max(1, runs + warmup))]
    for i in range(warmup):
        infer_model(sample[i % len(sample)][None, :]).numpy()

    times_ms: List[float] = []
    for i in range(runs):
        x = sample[i % len(sample)][None, :]
        t0 = time.perf_counter()
        infer_model(x).numpy()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    stats = _latency_stats(times_ms)
    stats["runs"] = runs
    stats["real_samples"] = int(len(X))
    return stats


def _fmt(val, suffix: str = "", digits: int = 4) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def build_markdown_report(
    classes_sha: str,
    num_classes: int,
    cnn_metrics: Optional[dict],
    yolo_metrics: Optional[dict],
    cnn_timing: Optional[dict],
    yolo_timing: Optional[dict],
    landmark_metrics: Optional[dict],
    landmark_timing: Optional[dict],
    alignment_status: str,
    warmup: int,
    runs: int,
    device: str,
) -> str:
    lines: List[str] = [
        "# ASL Alphabet Recognition — Model Benchmark",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Canonical classes:** `{num_classes}` (SHA-256: `{classes_sha[:16]}...`)",
        f"- **Class-order alignment:** **{alignment_status}**",
        f"- **Timing protocol:** batch=1, warmup=`{warmup}`, timed runs=`{runs}`, device=`{device}`",
        "",
        "## Quality and Model-Only Timing",
        "",
        "| Metric | CNN classifier | Landmark classifier | YOLOv5 detector |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Quality** | Accuracy {_fmt(cnn_metrics.get('test_accuracy') if cnn_metrics else None)}; macro F1 {_fmt(cnn_metrics.get('macro_f1') if cnn_metrics else None)} | Accuracy {_fmt(landmark_metrics.get('test_accuracy') if landmark_metrics else None)}; macro F1 {_fmt(landmark_metrics.get('macro_f1') if landmark_metrics else None)} | mAP@0.5 {_fmt(yolo_metrics.get('map50') if yolo_metrics else None)}; mAP@0.5:0.95 {_fmt(yolo_metrics.get('map50_95') if yolo_metrics else None)} |",
        f"| **Test Samples / Classes** | {cnn_metrics.get('test_samples', 'N/A') if cnn_metrics else 'N/A'} / {cnn_metrics.get('num_classes', 'N/A') if cnn_metrics else 'N/A'} | {landmark_metrics.get('kaggle_test_metrics', {}).get('samples', 'N/A') if landmark_metrics else 'N/A'} / {landmark_metrics.get('kaggle_test_metrics', {}).get('classes_evaluated', 'N/A') if landmark_metrics else 'N/A'} | {yolo_metrics.get('eval_images', 'N/A') if yolo_metrics else 'N/A'} images / {yolo_metrics.get('num_classes', 'N/A') if yolo_metrics else 'N/A'} |",
        f"| **Secondary Quality** | Loss {_fmt(cnn_metrics.get('test_loss') if cnn_metrics else None)} | ECE {_fmt(landmark_metrics.get('test_ece') if landmark_metrics else None)} | P {_fmt(yolo_metrics.get('precision') if yolo_metrics else None)} / R {_fmt(yolo_metrics.get('recall') if yolo_metrics else None)} |",
        f"| **Checkpoint Size** | {_fmt(cnn_metrics.get('model_size_mb') if cnn_metrics else None, ' MB', 2)} | {_fmt(landmark_metrics.get('model_size_mb') if landmark_metrics else None, ' MB', 2)} | {_fmt(yolo_metrics.get('model_size_mb') if yolo_metrics else None, ' MB', 2)} |",
        f"| **Mean Model Latency** | {_fmt(cnn_timing.get('mean_ms') if cnn_timing else None, ' ms', 2)} | {_fmt(landmark_timing.get('mean_ms') if landmark_timing else None, ' ms', 2)} | {_fmt(yolo_timing.get('mean_ms') if yolo_timing else None, ' ms', 2)} |",
        f"| **Median / p95 Latency** | {_fmt(cnn_timing.get('median_ms') if cnn_timing else None, ' ms', 2)} / {_fmt(cnn_timing.get('p95_ms') if cnn_timing else None, ' ms', 2)} | {_fmt(landmark_timing.get('median_ms') if landmark_timing else None, ' ms', 2)} / {_fmt(landmark_timing.get('p95_ms') if landmark_timing else None, ' ms', 2)} | {_fmt(yolo_timing.get('median_ms') if yolo_timing else None, ' ms', 2)} / {_fmt(yolo_timing.get('p95_ms') if yolo_timing else None, ' ms', 2)} |",
        f"| **Throughput (model only)** | {_fmt(cnn_timing.get('fps') if cnn_timing else None, ' FPS', 2)} | {_fmt(landmark_timing.get('fps') if landmark_timing else None, ' FPS', 2)} | {_fmt(yolo_timing.get('fps') if yolo_timing else None, ' FPS', 2)} |",
        f"| **Training Time** | {_fmt(cnn_metrics.get('training_seconds') if cnn_metrics else None, ' s', 1)} | {_fmt(landmark_metrics.get('training_seconds') if landmark_metrics else None, ' s', 1)} | {_fmt(yolo_metrics.get('training_seconds') if yolo_metrics else None, ' s', 1)} |",
        "",
        "## Interpretation Notes",
        "",
        "- **Pipeline scope:** These are model-only timings. Webcam FPS also includes camera capture, MediaPipe processing, feature or crop preparation, overlays, and display. The landmark timing uses precomputed features, so it excludes MediaPipe.",
        "- **Single-stage vs two-stage:** YOLOv5 localizes and classifies the hand in a single forward pass without needing MediaPipe at inference time.",
        "- **Metric comparability:** CNN and landmark accuracy measure different classifier inputs; YOLO mAP measures detection and is not directly comparable. The landmark classifier has 28 outputs and excludes `nothing`; CNN has 29 classes. Test sample counts are shown to expose coverage differences.",
        "- **Zero cloud dependency:** All weights, metrics, and timing probes run 100% locally.",
        "",
    ]
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark ASL model quality and inference latency locally.")
    parser.add_argument("--cnn-weights", type=Path, default=config.CNN_BEST_MODEL)
    parser.add_argument("--cnn-metrics", type=Path, default=config.CNN_METRICS_JSON)
    parser.add_argument("--cnn-test-dir", type=Path, default=config.CNN_DATA_DIR / "test")
    parser.add_argument("--yolo-weights", type=Path, default=config.YOLO_BEST_MODEL)
    parser.add_argument("--yolo-metrics", type=Path, default=config.YOLO_METRICS_JSON)
    parser.add_argument("--yolo-test-dir", type=Path, default=config.YOLO_DATA_DIR / "images" / "test")
    parser.add_argument("--yolov5-dir", type=Path, default=config.DEFAULT_YOLOV5_DIR)
    parser.add_argument("--landmark-weights", type=Path, default=config.LANDMARKS_BEST_MODEL)
    parser.add_argument("--landmark-meta", type=Path, default=config.LANDMARKS_FEATURE_META)
    parser.add_argument("--landmark-metrics", type=Path, default=config.LANDMARKS_METRICS_JSON)
    parser.add_argument("--landmark-test-npz", type=Path, default=config.LANDMARKS_TEST_NPZ)
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--output-md", type=Path, default=config.BENCHMARK_MD)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="cpu")
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    classes, classes_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    cnn_metrics = _load_json_if_exists(args.cnn_metrics)
    yolo_metrics = _load_json_if_exists(args.yolo_metrics)
    landmark_metrics = _load_json_if_exists(args.landmark_metrics)

    # Verify canonical class-order SHA-256 across both models.
    mismatches: List[str] = []
    if cnn_metrics and cnn_metrics.get("classes_sha256") != classes_sha:
        mismatches.append("CNN metrics classes_sha256 differs from canonical classes")
    if yolo_metrics and yolo_metrics.get("classes_sha256") != classes_sha:
        mismatches.append("YOLOv5 metrics classes_sha256 differs from canonical classes")
    if landmark_metrics and landmark_metrics.get("classes_sha256") != classes_sha:
        mismatches.append("Landmark metrics classes_sha256 differs from canonical classes")

    if mismatches:
        alignment_status = "MISMATCH (" + "; ".join(mismatches) + ")"
        print(f"[WARNING] {alignment_status}")
    elif sum(bool(x) for x in (cnn_metrics, yolo_metrics, landmark_metrics)) > 1:
        alignment_status = "MATCH (available model artifacts share the canonical fingerprint)"
    else:
        alignment_status = "PARTIAL (one or fewer model metrics files present)"

    cnn_img_size = int(cnn_metrics.get("img_size", config.IMG_SIZE)) if cnn_metrics else config.IMG_SIZE
    yolo_img_size = int(yolo_metrics.get("img_size", config.YOLO_IMG_SIZE)) if yolo_metrics else config.YOLO_IMG_SIZE

    print("[BENCH] Timing Model 1 (CNN)...")
    cnn_timing = benchmark_cnn(
        weights_path=args.cnn_weights,
        test_dir=args.cnn_test_dir,
        img_size=cnn_img_size,
        warmup=args.warmup,
        runs=args.runs,
        device=args.device if args.device != "0" else "auto",
    )

    print("[BENCH] Timing Model 2 (YOLOv5)...")
    yolo_timing = benchmark_yolo(
        weights_path=args.yolo_weights,
        yolov5_dir=args.yolov5_dir,
        test_dir=args.yolo_test_dir,
        img_size=yolo_img_size,
        warmup=args.warmup,
        runs=args.runs,
        device=args.device,
    )

    print("[BENCH] Timing Model 3 (landmarks)...")
    landmark_timing = benchmark_landmarks(
        weights_path=args.landmark_weights,
        meta_path=args.landmark_meta,
        test_npz=args.landmark_test_npz,
        canonical_classes=classes,
        warmup=args.warmup,
        runs=args.runs,
        device=args.device if args.device != "0" else "auto",
    )

    md = build_markdown_report(
        classes_sha=classes_sha,
        num_classes=len(classes),
        cnn_metrics=cnn_metrics,
        yolo_metrics=yolo_metrics,
        cnn_timing=cnn_timing,
        yolo_timing=yolo_timing,
        landmark_metrics=landmark_metrics,
        landmark_timing=landmark_timing,
        alignment_status=alignment_status,
        warmup=args.warmup,
        runs=args.runs,
        device=args.device,
    )

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"[BENCH] Saved Markdown report -> {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
