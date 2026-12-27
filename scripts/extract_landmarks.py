"""Extract normalized MediaPipe 21-landmark & geometric feature arrays (.npz).

Feature modes (`--features`):
  - `raw63` : 63 wrist-centered, unit-max-radius (x, y, z) coordinates
  - `geo`   : (default) 63 raw normalized coords + 47 scale-invariant geometric features = 110 dims:
              * 10 pairwise fingertip distances  (tips: 4, 8, 12, 16, 20)
              *  5 fingertip-to-wrist distances
              *  5 tip-to-wrist / MCP-to-wrist curl ratios
              * 12 thumb-tip (4) to finger MCP/PIP/DIP distances (resolves A/T/S/M/N/E)
              * 15 joint bend angles (cos(theta) at 3 joints per finger, bounded in [-1, 1])

Both raw normalized coordinates `X_raw` (N, 63) AND engineered features `X` (N, D)
are saved to E:\\alpha\\data\\landmarks\\{train,val,test}.npz so train_landmarks.py can
apply mirror, 2D rotation, and jitter augmentations directly on the 3D skeleton
before recomputing exact consistent geometric features.

ZERO external APIs or cloud inference calls.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402

LANDMARKS_DATA_DIR: Path = config.DATA_DIR / "landmarks"

FINGERTIPS: Tuple[int, ...] = (4, 8, 12, 16, 20)
FINGER_MCPS: Tuple[int, ...] = (2, 5, 9, 13, 17)
# Thumb tip (4) to non-thumb MCP/PIP/DIP joints — separates closed-fist signs A/T/S/M/N/E.
THUMB_ANCHOR_JOINTS: Tuple[int, ...] = (5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19)
# 15 joint angle triplets (parent, vertex, child) across all 5 fingers.
JOINT_ANGLE_TRIPLETS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (1, 2, 3), (2, 3, 4),          # thumb
    (0, 5, 6), (5, 6, 7), (6, 7, 8),          # index
    (0, 9, 10), (9, 10, 11), (10, 11, 12),    # middle
    (0, 13, 14), (13, 14, 15), (14, 15, 16),  # ring
    (0, 17, 18), (17, 18, 19), (18, 19, 20),  # pinky
)
TIP_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (FINGERTIPS[i], FINGERTIPS[j])
    for i in range(len(FINGERTIPS))
    for j in range(i + 1, len(FINGERTIPS))
)
GEO_FEATURE_DIM: int = 63 + len(TIP_PAIRS) + len(FINGERTIPS) * 2 + len(THUMB_ANCHOR_JOINTS) + len(JOINT_ANGLE_TRIPLETS)


def normalize_landmarks_3d(
    landmarks,
    img_w: float = 1.0,
    img_h: float = 1.0,
) -> np.ndarray:
    """Convert 21 MediaPipe landmarks to aspect-ratio-correct, wrist-centered (21, 3) float32.

    MediaPipe returns x normalized by image width (W) and y by height (H).
    Scaling by (img_w, img_h, img_w) prevents horizontal stretching/squashing when
    training on square (200x200) Kaggle images and inferring on 4:3 or 16:9 webcams.
    """
    coords = np.array(
        [[lm.x * img_w, lm.y * img_h, lm.z * img_w] for lm in landmarks],
        dtype=np.float32,
    )
    coords -= coords[0]  # translation invariance (wrist -> origin)
    max_dist = float(np.max(np.linalg.norm(coords, axis=1)))
    if max_dist > 1e-6:
        coords /= max_dist  # scale invariance (hand distance from camera)
    return coords


def normalize_landmarks(landmarks, img_w: float = 1.0, img_h: float = 1.0) -> np.ndarray:
    """Backward-compatible wrapper returning flattened (63,) float32 coords."""
    return normalize_landmarks_3d(landmarks, img_w=img_w, img_h=img_h).reshape(-1).astype(np.float32)


def build_features_batch(coords_batch: np.ndarray, mode: str = "geo") -> np.ndarray:
    """Vectorized feature builder shared identically by extraction, training, and webcam.

    Args:
      coords_batch: array of shape (N, 21, 3), wrist-centered & max-distance scaled.
      mode: 'raw63' (63 dims) or 'geo' (110 dims).
    Returns:
      float32 array of shape (N, D).
    """
    coords = np.asarray(coords_batch, dtype=np.float32)
    if coords.ndim == 2:
        coords = coords[np.newaxis, :, :]
    n = coords.shape[0]
    raw63 = coords.reshape(n, 63)
    if mode == "raw63":
        return raw63
    if mode != "geo":
        raise ValueError(f"Unsupported feature mode: {mode}")

    # 1. Pairwise fingertip distances: (N, 10)
    tip_i = np.array([a for a, _ in TIP_PAIRS])
    tip_j = np.array([b for _, b in TIP_PAIRS])
    tip_dists = np.linalg.norm(coords[:, tip_i, :] - coords[:, tip_j, :], axis=2)

    # 2. Fingertip-to-wrist distances & tip/MCP curl ratios: (N, 5) each
    tips_idx = np.array(FINGERTIPS)
    mcps_idx = np.array(FINGER_MCPS)
    tip_wrist = np.linalg.norm(coords[:, tips_idx, :], axis=2)
    mcp_wrist = np.linalg.norm(coords[:, mcps_idx, :], axis=2)
    curl_ratios = tip_wrist / (mcp_wrist + 1e-6)

    # 3. Thumb tip (4) to finger MCP/PIP/DIP distances: (N, 12)
    anchor_idx = np.array(THUMB_ANCHOR_JOINTS)
    thumb_dists = np.linalg.norm(
        coords[:, 4:5, :] - coords[:, anchor_idx, :],
        axis=2,
    )

    # 4. Joint bend angles as cos(theta) in [-1, 1]: (N, 15)
    p_idx = np.array([a for a, _, _ in JOINT_ANGLE_TRIPLETS])
    v_idx = np.array([b for _, b, _ in JOINT_ANGLE_TRIPLETS])
    c_idx = np.array([c for _, _, c in JOINT_ANGLE_TRIPLETS])
    v1 = coords[:, p_idx, :] - coords[:, v_idx, :]
    v2 = coords[:, c_idx, :] - coords[:, v_idx, :]
    n1 = np.linalg.norm(v1, axis=2)
    n2 = np.linalg.norm(v2, axis=2)
    dot = np.sum(v1 * v2, axis=2)
    cos_angles = np.clip(dot / (n1 * n2 + 1e-6), -1.0, 1.0)

    return np.concatenate(
        [raw63, tip_dists, tip_wrist, curl_ratios, thumb_dists, cos_angles],
        axis=1,
    ).astype(np.float32)


def extract_landmark_features(
    landmarks,
    mode: str = "geo",
    img_w: float = 1.0,
    img_h: float = 1.0,
) -> np.ndarray:
    """Single-hand helper for src/webcam_infer.py."""
    coords = normalize_landmarks_3d(landmarks, img_w=img_w, img_h=img_h)
    return build_features_batch(coords[np.newaxis, :, :], mode=mode)[0]


def _detect_layout(source_dir: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    train_dir = source_dir / "train"
    if train_dir.exists():
        has_subdirs = any(p.is_dir() for p in train_dir.iterdir())
        return "class_dirs" if has_subdirs else "yolo_flat"
    return "raw_class_dirs"


def _iter_split_images(
    source_dir: Path,
    split: str,
    classes: List[str],
    layout: str,
    max_per_class: int,
    seed: int,
) -> List[Tuple[str, Path]]:
    items: List[Tuple[str, Path]] = []
    if layout == "class_dirs":
        split_dir = source_dir / split
        for cls_name in classes:
            cls_dir = split_dir / cls_name
            if not cls_dir.exists():
                continue
            files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTS)
            if max_per_class > 0:
                files = files[:max_per_class]
            items.extend((cls_name, p) for p in files)
    elif layout == "yolo_flat":
        split_dir = source_dir / split
        class_set = set(classes)
        per_cls: Dict[str, List[Path]] = {c: [] for c in classes}
        for p in sorted(split_dir.iterdir()):
            if not (p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTS):
                continue
            cls_name = p.stem.split("_", 1)[0]
            if cls_name in class_set:
                per_cls[cls_name].append(p)
        for cls_name in classes:
            files = per_cls[cls_name][:max_per_class] if max_per_class > 0 else per_cls[cls_name]
            items.extend((cls_name, p) for p in files)
    elif layout == "raw_class_dirs":
        # Deterministic 80/10/10 split directly from data/raw (matches prepare_dataset.py SEED=42).
        name_to_id = {c: i for i, c in enumerate(classes)}
        for cls_name in classes:
            cls_dir = source_dir / cls_name
            if not cls_dir.exists():
                continue
            files = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTS)
            rng = random.Random(seed + name_to_id[cls_name])
            rng.shuffle(files)
            if max_per_class > 0:
                files = files[:max_per_class]
            n = len(files)
            n_train = int(round(n * config.SPLITS[0]))
            n_val = int(round(n * config.SPLITS[1]))
            if split == "train":
                chosen = files[:n_train]
            elif split == "val":
                chosen = files[n_train:n_train + n_val]
            else:
                chosen = files[n_train + n_val:]
            items.extend((cls_name, p) for p in chosen)
    else:
        raise ValueError(f"Unsupported layout: {layout}")
    return items


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract normalized 21-point MediaPipe landmarks & geometric features (.npz).",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=config.YOLO_DATA_DIR / "images",
        help="Image root (default: E:\\alpha\\data\\yolo\\images; also supports data\\cnn or data\\raw\\asl_alphabet_train\\asl_alphabet_train).",
    )
    parser.add_argument(
        "--source-layout",
        choices=("auto", "class_dirs", "yolo_flat", "raw_class_dirs"),
        default="auto",
    )
    parser.add_argument(
        "--features",
        choices=("geo", "raw63"),
        default="geo",
        help="Feature representation: 'geo' (110 dims, default) or 'raw63' (63 dims).",
    )
    parser.add_argument("--max-per-class", type=int, default=0, help="Optional cap per class (0 = all available).")
    parser.add_argument("--output-dir", type=Path, default=LANDMARKS_DATA_DIR)
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--min-det-conf", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    classes, classes_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    name_to_id = {name: idx for idx, name in enumerate(classes)}
    layout = _detect_layout(args.source_dir, args.source_layout)
    expected_dim = GEO_FEATURE_DIM if args.features == "geo" else 63

    print(f"[CLASSES]  Loaded {len(classes)} canonical classes (sha256={classes_sha[:12]}...)")
    print(f"[SOURCE]   {args.source_dir} (layout={layout}, min_det_conf={args.min_det_conf}, max_per_class={args.max_per_class})")
    print(f"[FEATURES] mode={args.features} (dim={expected_dim})")

    import cv2
    import mediapipe as mp

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mp_hands = mp.solutions.hands

    report: Dict[str, dict] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(args.source_dir.resolve()),
        "source_layout": layout,
        "feature_mode": args.features,
        "feature_dim": expected_dim,
        "max_per_class": args.max_per_class,
        "min_det_conf": args.min_det_conf,
        "classes_sha256": classes_sha,
        "num_classes": len(classes),
        "classes": classes,
        "splits": {},
        "per_class_train_saved": {c: 0 for c in classes},
    }

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=args.min_det_conf,
    ) as hands:
        for split in ("train", "val", "test"):
            items = _iter_split_images(
                args.source_dir, split, classes, layout, args.max_per_class, args.seed
            )
            raw_list: List[np.ndarray] = []
            ys: List[int] = []
            unreadable = 0
            zero_hand = 0
            nothing_skipped = 0

            print(f"\n[SPLIT] Processing '{split}' ({len(items)} images)...")
            for idx, (cls_name, img_path) in enumerate(items, start=1):
                if cls_name.lower() == "nothing":
                    nothing_skipped += 1
                    continue

                bgr = cv2.imread(str(img_path))
                if bgr is None or bgr.size == 0:
                    unreadable += 1
                    continue

                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if not res.multi_hand_landmarks:
                    zero_hand += 1
                    continue

                img_h, img_w = bgr.shape[:2]
                coords = normalize_landmarks_3d(
                    res.multi_hand_landmarks[0].landmark,
                    img_w=float(img_w),
                    img_h=float(img_h),
                )
                raw_list.append(coords)
                ys.append(name_to_id[cls_name])
                if split == "train":
                    report["per_class_train_saved"][cls_name] += 1

                if idx % 1000 == 0 or idx == len(items):
                    print(f"  {split}: {idx}/{len(items)} scanned, saved={len(raw_list)}")

            if raw_list:
                X_raw_3d = np.stack(raw_list, axis=0).astype(np.float32)  # (N, 21, 3)
                X = build_features_batch(X_raw_3d, mode=args.features)    # (N, D)
                X_raw = X_raw_3d.reshape(len(raw_list), 63)
            else:
                X_raw = np.zeros((0, 63), dtype=np.float32)
                X = np.zeros((0, expected_dim), dtype=np.float32)
            y = np.array(ys, dtype=np.int64)

            out_npz = args.output_dir / f"{split}.npz"
            np.savez_compressed(
                out_npz,
                X=X,
                X_raw=X_raw,
                y=y,
                feature_mode=np.array(args.features),
                feature_dim=np.array(expected_dim),
                classes=np.array(classes, dtype=object),
                classes_sha256=np.array(classes_sha),
            )
            report["splits"][split] = {
                "total_images": len(items),
                "saved_samples": int(len(y)),
                "unreadable": unreadable,
                "zero_hand_skipped": zero_hand,
                "nothing_skipped": nothing_skipped,
                "X_shape": list(X.shape),
                "X_raw_shape": list(X_raw.shape),
                "y_shape": list(y.shape),
                "npz_path": str(out_npz.resolve()),
            }
            print(
                f"  -> Saved {out_npz} | X={X.shape} | X_raw={X_raw.shape} "
                f"| zero_hand_skipped={zero_hand} | nothing_skipped={nothing_skipped}"
            )

    report_path = args.output_dir / "extract_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Extraction complete. Report -> {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
