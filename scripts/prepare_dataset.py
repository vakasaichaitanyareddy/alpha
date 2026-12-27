"""Prepare local ASL Alphabet datasets for both CNN (Model 1) and YOLOv5 (Model 2).

Pipeline steps:
1. Safely extract archive.zip into data/raw if --raw-dir does not exist (unless --no-extract).
2. Discover class folders and write/verify the SINGLE canonical classes.json + classes.txt.
3. Verify each image file (non-empty, readable by OpenCV, valid shape); log skips.
4. Create deterministic stratified train/val/test splits (default 80/10/10, SEED=42).
5. Run MediaPipe Hands locally to:
   - Extract padded square 128x128 hand crops for Model 1 (CNN).
   - Generate normalized YOLO labels (class_id x_center y_center width height) for Model 2.
   - Handle `nothing` cleanly: full-frame 128x128 resize for CNN, empty .txt background label for YOLO.
   - Handle zero-hand detections on sign classes gracefully without crashing (logged in report).
6. Write data/yolo/data.yaml and data/prepare_report.json.

ZERO external APIs or cloud calls are used.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

# Allow running as `python scripts/prepare_dataset.py` from project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


# ---------------------------------------------------------------------------
# Safe archive extraction
# ---------------------------------------------------------------------------
def safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive while blocking path-traversal ('Zip Slip') entries."""
    archive_path = Path(archive_path).resolve()
    dest_dir = Path(dest_dir).resolve()

    if not archive_path.exists():
        raise FileNotFoundError(
            f"Archive not found: {archive_path}\n"
            "Pass --raw-dir pointing to an extracted folder, or --archive <path>."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] Extracting {archive_path} -> {dest_dir} (this may take a few minutes)...")

    with zipfile.ZipFile(archive_path, "r") as zf:
        members = zf.infolist()
        for idx, member in enumerate(members, start=1):
            target_path = (dest_dir / member.filename).resolve()
            # Guard against entries like "../../evil.txt".
            if dest_dir not in target_path.parents and target_path != dest_dir:
                raise ValueError(f"Blocked unsafe zip entry path: {member.filename}")
            zf.extract(member, dest_dir)
            if idx % 10000 == 0 or idx == len(members):
                print(f"  extracted {idx:,}/{len(members):,} entries")

    print("[EXTRACT] Done.")


# ---------------------------------------------------------------------------
# Canonical class mapping (single source of truth for CNN & YOLOv5)
# ---------------------------------------------------------------------------
def write_or_verify_canonical_classes(
    raw_dir: Path,
    classes_json: Path,
    classes_txt: Path,
) -> Tuple[List[str], Dict[str, int], str]:
    """Create canonical classes.json + classes.txt once, or verify existing files match.

    Why class ordering MUST stay identical across CNN and YOLOv5:
    - CNN (Keras) outputs probabilities of shape (B, C) where index i is classes[i].
    - YOLOv5 stores integer class_id in every .txt label and looks up names[class_id]
      in data.yaml.
    If these files drifted, CNN index 5 ('F') and YOLO class_id 5 could silently
    refer to different ASL letters.
    """
    discovered = sorted(
        p.name for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not discovered:
        raise RuntimeError(f"No class subdirectories found in: {raw_dir}")

    if classes_json.exists() and classes_txt.exists():
        existing, sha = config.load_canonical_classes(classes_json, classes_txt)
        if existing != discovered:
            raise ValueError(
                "CRITICAL: Raw dataset class folders do not match existing canonical class files!\n"
                f"  Existing canonical ({len(existing)}): {existing}\n"
                f"  Discovered folders ({len(discovered)}): {discovered}\n"
                "Refusing to overwrite automatically to prevent silent label drift."
            )
        print(f"[CLASSES] Verified existing canonical mapping ({len(existing)} classes, sha256={sha[:12]}...)")
        return existing, {name: i for i, name in enumerate(existing)}, sha

    classes_json.parent.mkdir(parents=True, exist_ok=True)
    classes_txt.parent.mkdir(parents=True, exist_ok=True)

    name_to_id = {name: idx for idx, name in enumerate(discovered)}
    id_to_name = {str(idx): name for idx, name in enumerate(discovered)}
    sha = config.compute_classes_sha256(discovered)

    payload = {
        "classes": discovered,
        "name_to_id": name_to_id,
        "id_to_name": id_to_name,
        "num_classes": len(discovered),
        "source_order": "sorted_directory_names_ascii",
        "classes_sha256": sha,
    }
    classes_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    classes_txt.write_text("\n".join(discovered) + "\n", encoding="utf-8")

    print(f"[CLASSES] Wrote canonical mapping ({len(discovered)} classes, sha256={sha[:12]}...):")
    print(f"          {classes_json}")
    print(f"          {classes_txt}")
    return discovered, name_to_id, sha


# ---------------------------------------------------------------------------
# Hand bounding-box & crop helpers (reused conceptually in webcam_infer.py)
# ---------------------------------------------------------------------------
def landmarks_to_normalized_box(
    landmarks,
    margin: float = config.CROP_MARGIN,
) -> Tuple[float, float, float, float]:
    """Convert 21 MediaPipe normalized landmarks to a padded, clamped box.

    Coordinate normalization:
    MediaPipe already returns (lm.x, lm.y) normalized to [0.0, 1.0] relative
    to image width (W) and height (H). We take the tight min/max envelope,
    expand each side by `margin` * box_dim, and clamp back to [0.0, 1.0].
    """
    xs = [lm.x for lm in landmarks]
    ys = [lm.y for lm in landmarks]

    x_min = max(0.0, min(xs))
    y_min = max(0.0, min(ys))
    x_max = min(1.0, max(xs))
    y_max = min(1.0, max(ys))

    box_w = max(x_max - x_min, 1e-6)
    box_h = max(y_max - y_min, 1e-6)

    pad_x = box_w * margin
    pad_y = box_h * margin

    px_min = max(0.0, x_min - pad_x)
    py_min = max(0.0, y_min - pad_y)
    px_max = min(1.0, x_max + pad_x)
    py_max = min(1.0, y_max + pad_y)
    return px_min, py_min, px_max, py_max


def norm_box_to_yolo(
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
) -> Tuple[float, float, float, float]:
    """Convert normalized corners (x_min, y_min, x_max, y_max) to YOLO format.

    YOLO label format per line:
      <class_id> <x_center> <y_center> <width> <height>
    where all four spatial values are normalized to [0.0, 1.0]:
      x_center = (x_min + x_max) / 2
      y_center = (y_min + y_max) / 2
      width    =  x_max - x_min
      height   =  y_max - y_min
    """
    w = max(0.0, min(1.0, x_max - x_min))
    h = max(0.0, min(1.0, y_max - y_min))
    xc = max(0.0, min(1.0, x_min + w / 2.0))
    yc = max(0.0, min(1.0, y_min + h / 2.0))
    return xc, yc, w, h


def crop_square_from_norm_box(
    image_bgr,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    img_size: int,
):
    """Extract a square-centered crop around the hand box and resize to img_size.

    Using a square crop prevents distorting aspect ratios of narrow/tall signs
    (such as 'I', 'B', or 'L') when resizing to (img_size, img_size, 3).
    """
    import cv2

    h, w = image_bgr.shape[:2]
    px1 = int(round(x_min * w))
    py1 = int(round(y_min * h))
    px2 = int(round(x_max * w))
    py2 = int(round(y_max * h))

    cx = (px1 + px2) // 2
    cy = (py1 + py2) // 2
    half_side = max(px2 - px1, py2 - py1, 2) // 2

    sx1 = max(0, cx - half_side)
    sy1 = max(0, cy - half_side)
    sx2 = min(w, cx + half_side)
    sy2 = min(h, cy + half_side)

    if sx2 <= sx1 or sy2 <= sy1:
        return None

    crop = image_bgr[sy1:sy2, sx1:sx2]
    return cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)


def compute_split_counts(n: int, splits: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Deterministically split n items into (n_train, n_val, n_test)."""
    train_r, val_r, _ = splits
    n_train = int(round(n * train_r))
    n_val = int(round(n * val_r))
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_val = max(1, min(n - n_train - 1, n_val))
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def write_yolo_data_yaml(
    yolo_dir: Path,
    yaml_path: Path,
    classes: List[str],
) -> None:
    """Write YOLOv5 data.yaml using exact canonical class indices."""
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        # Forward slashes stay valid across Windows, Linux, and Colab/Drive.
        "path": str(yolo_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": classes,
    }
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"[YOLO] Wrote dataset config: {yaml_path} (nc={len(classes)})")


def prepare_output_dirs(cnn_dir: Path, yolo_dir: Path, classes: List[str], overwrite: bool) -> None:
    """Create (and optionally clear) CNN and YOLO split folders."""
    if overwrite:
        for d in (cnn_dir, yolo_dir):
            if d.exists():
                shutil.rmtree(d)
                print(f"[CLEAN] Removed previous output dir: {d}")

    for split in ("train", "val", "test"):
        for cls_name in classes:
            (cnn_dir / split / cls_name).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Main dataset preparation routine
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify ASL images, generate 128x128 CNN crops & normalized YOLO labels.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=config.ARCHIVE_PATH,
        help=f"Path to Kaggle archive.zip (default: {config.ARCHIVE_PATH})",
    )
    parser.add_argument(
        "--extract-dir",
        type=Path,
        default=config.RAW_EXTRACT_DIR,
        help=f"Target folder when extracting archive.zip (default: {config.RAW_EXTRACT_DIR})",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=config.DEFAULT_RAW_DIR,
        help=f"Directory containing per-class folders (default: {config.DEFAULT_RAW_DIR})",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Do not extract archive.zip even if --raw-dir does not exist.",
    )
    parser.add_argument(
        "--cnn-dir",
        type=Path,
        default=config.CNN_DATA_DIR,
        help=f"Output folder for 128x128 CNN crops (default: {config.CNN_DATA_DIR})",
    )
    parser.add_argument(
        "--yolo-dir",
        type=Path,
        default=config.YOLO_DATA_DIR,
        help=f"Output folder for YOLOv5 images/labels/data.yaml (default: {config.YOLO_DATA_DIR})",
    )
    parser.add_argument(
        "--classes-json",
        type=Path,
        default=config.CLASSES_JSON,
        help=f"Canonical classes.json path (default: {config.CLASSES_JSON})",
    )
    parser.add_argument(
        "--classes-txt",
        type=Path,
        default=config.CLASSES_TXT,
        help=f"Canonical classes.txt path (default: {config.CLASSES_TXT})",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=config.PREPARE_REPORT_JSON,
        help=f"Output JSON stats report path (default: {config.PREPARE_REPORT_JSON})",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=0,
        help="Cap images per class for quick smoke testing (0 = use ALL images).",
    )
    parser.add_argument(
        "--min-det-conf",
        type=float,
        default=config.MIN_DET_CONF,
        help=f"MediaPipe Hands minimum detection confidence (default: {config.MIN_DET_CONF})",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=config.IMG_SIZE,
        help=f"Output CNN crop size (default: {config.IMG_SIZE} -> 128x128)",
    )
    parser.add_argument(
        "--crop-margin",
        type=float,
        default=config.CROP_MARGIN,
        help=f"Fractional padding around detected hand box (default: {config.CROP_MARGIN})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.SEED,
        help=f"Random seed for deterministic splits (default: {config.SEED})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete previous data/cnn and data/yolo outputs before regenerating.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=config.CACHE_DIR,
        help=f"Local cache/temp directory (default: {config.CACHE_DIR})",
    )
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    # 1. Extract zip safely if needed.
    if not args.raw_dir.exists():
        if args.no_extract:
            raise FileNotFoundError(
                f"Raw dataset directory does not exist and --no-extract was set: {args.raw_dir}"
            )
        safe_extract_zip(args.archive, args.extract_dir)
        if not args.raw_dir.exists():
            raise FileNotFoundError(
                f"Extraction finished, but expected --raw-dir was not found: {args.raw_dir}\n"
                "Inspect the extracted directory structure and pass --raw-dir explicitly."
            )

    # 2. Import CV/ML dependencies only after CLI validation succeeds.
    import cv2
    import mediapipe as mp

    # 3. Canonical class mapping shared across CNN & YOLOv5.
    classes, name_to_id, classes_sha = write_or_verify_canonical_classes(
        raw_dir=args.raw_dir,
        classes_json=args.classes_json,
        classes_txt=args.classes_txt,
    )

    prepare_output_dirs(args.cnn_dir, args.yolo_dir, classes, overwrite=args.overwrite)
    write_yolo_data_yaml(args.yolo_dir, args.yolo_dir / "data.yaml", classes)

    # 4. Initialize MediaPipe Hands (local CPU graph; zero cloud calls).
    mp_hands = mp.solutions.hands

    totals: Dict[str, int] = {
        "total_seen": 0,
        "valid_images": 0,
        "empty_files": 0,
        "unreadable_files": 0,
        "mediapipe_detected": 0,
        "mediapipe_zero_hand": 0,
        "cnn_written": 0,
        "yolo_written": 0,
        "yolo_background_written": 0,
        "skipped_no_hand_non_nothing": 0,
        "skipped_invalid_crop": 0,
    }
    per_class: Dict[str, dict] = {}

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=args.min_det_conf,
    ) as hands:
        for class_name in classes:
            class_id = name_to_id[class_name]
            is_nothing = class_name.lower() == "nothing"
            class_dir = args.raw_dir / class_name

            # Deterministic filename sort before seeded shuffle.
            all_files = sorted(
                p for p in class_dir.iterdir()
                if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTS
            )
            rng = random.Random(args.seed + class_id)
            rng.shuffle(all_files)

            if args.max_per_class and args.max_per_class > 0:
                selected_files = all_files[: args.max_per_class]
            else:
                selected_files = all_files

            n_train, n_val, _ = compute_split_counts(len(selected_files), config.SPLITS)
            split_assignments: List[Tuple[str, Path]] = []
            for idx, path in enumerate(selected_files):
                if idx < n_train:
                    split = "train"
                elif idx < n_train + n_val:
                    split = "val"
                else:
                    split = "test"
                split_assignments.append((split, path))

            stats = {
                "class_id": class_id,
                "is_nothing": is_nothing,
                "total_available": len(all_files),
                "total_seen": 0,
                "valid_images": 0,
                "empty_files": 0,
                "unreadable_files": 0,
                "mediapipe_detected": 0,
                "mediapipe_zero_hand": 0,
                "cnn_written": 0,
                "yolo_written": 0,
                "yolo_background_written": 0,
                "skipped_no_hand_non_nothing": 0,
                "skipped_invalid_crop": 0,
                "splits": {"train": 0, "val": 0, "test": 0},
                "sample_unreadable": [],
                "sample_zero_hand": [],
            }

            print(f"[{class_id:02d}/{len(classes)-1:02d}] Processing class '{class_name}' ({len(selected_files)} images)...")

            for split, img_path in split_assignments:
                stats["total_seen"] += 1
                totals["total_seen"] += 1

                # Guard 1: skip zero-byte files.
                try:
                    if img_path.stat().st_size == 0:
                        stats["empty_files"] += 1
                        totals["empty_files"] += 1
                        continue
                except OSError:
                    stats["unreadable_files"] += 1
                    totals["unreadable_files"] += 1
                    continue

                # Guard 2: skip corrupt/unreadable images.
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
                    stats["unreadable_files"] += 1
                    totals["unreadable_files"] += 1
                    if len(stats["sample_unreadable"]) < 20:
                        stats["sample_unreadable"].append(img_path.name)
                    continue

                stats["valid_images"] += 1
                totals["valid_images"] += 1

                # MediaPipe expects RGB channel order, whereas OpenCV loads BGR.
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                results = hands.process(img_rgb)
                has_hand = bool(results.multi_hand_landmarks)

                if has_hand:
                    stats["mediapipe_detected"] += 1
                    totals["mediapipe_detected"] += 1
                else:
                    stats["mediapipe_zero_hand"] += 1
                    totals["mediapipe_zero_hand"] += 1
                    if len(stats["sample_zero_hand"]) < 20:
                        stats["sample_zero_hand"].append(img_path.name)

                # Unique filename across splits/classes for YOLO flat folder structure.
                unique_stem = f"{class_name}_{img_path.stem}"
                cnn_out = args.cnn_dir / split / class_name / f"{img_path.stem}.jpg"
                yolo_img_out = args.yolo_dir / "images" / split / f"{unique_stem}{img_path.suffix.lower()}"
                yolo_lbl_out = args.yolo_dir / "labels" / split / f"{unique_stem}.txt"

                # Confirmed `nothing` handling:
                # - CNN: resize full frame to (img_size, img_size, 3)
                # - YOLO: copy image + write an EMPTY .txt label file (valid background image)
                if is_nothing:
                    resized = cv2.resize(img_bgr, (args.img_size, args.img_size), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(cnn_out), resized)
                    shutil.copy2(img_path, yolo_img_out)
                    yolo_lbl_out.write_text("", encoding="utf-8")

                    stats["cnn_written"] += 1
                    totals["cnn_written"] += 1
                    stats["yolo_written"] += 1
                    totals["yolo_written"] += 1
                    stats["yolo_background_written"] += 1
                    totals["yolo_background_written"] += 1
                    stats["splits"][split] += 1
                    continue

                # Non-`nothing` sign classes require a detected hand.
                if not has_hand:
                    stats["skipped_no_hand_non_nothing"] += 1
                    totals["skipped_no_hand_non_nothing"] += 1
                    continue

                hand_lms = results.multi_hand_landmarks[0].landmark
                x_min, y_min, x_max, y_max = landmarks_to_normalized_box(hand_lms, margin=args.crop_margin)

                # CNN crop (square-centered around hand bbox, resized to 128x128).
                crop_bgr = crop_square_from_norm_box(
                    img_bgr, x_min, y_min, x_max, y_max, img_size=args.img_size
                )
                if crop_bgr is None:
                    stats["skipped_invalid_crop"] += 1
                    totals["skipped_invalid_crop"] += 1
                    continue

                xc, yc, bw, bh = norm_box_to_yolo(x_min, y_min, x_max, y_max)
                if bw <= 0.0 or bh <= 0.0:
                    stats["skipped_invalid_crop"] += 1
                    totals["skipped_invalid_crop"] += 1
                    continue

                cv2.imwrite(str(cnn_out), crop_bgr)
                shutil.copy2(img_path, yolo_img_out)
                yolo_lbl_out.write_text(
                    f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n",
                    encoding="utf-8",
                )

                stats["cnn_written"] += 1
                totals["cnn_written"] += 1
                stats["yolo_written"] += 1
                totals["yolo_written"] += 1
                stats["splits"][split] += 1

            per_class[class_name] = stats
            print(
                f"     valid={stats['valid_images']} | detected={stats['mediapipe_detected']} "
                f"| zero_hand={stats['mediapipe_zero_hand']} | cnn={stats['cnn_written']} "
                f"| yolo={stats['yolo_written']} | skipped_no_hand={stats['skipped_no_hand_non_nothing']}"
            )

    # 5. Write detailed preparation report JSON.
    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "raw_dir": str(args.raw_dir.resolve()),
            "cnn_dir": str(args.cnn_dir.resolve()),
            "yolo_dir": str(args.yolo_dir.resolve()),
            "max_per_class": args.max_per_class,
            "min_det_conf": args.min_det_conf,
            "img_size": args.img_size,
            "crop_margin": args.crop_margin,
            "seed": args.seed,
            "splits": list(config.SPLITS),
            "nothing_policy": "full_frame_128x128_cnn_and_empty_label_yolo_background",
        },
        "canonical_classes": {
            "num_classes": len(classes),
            "classes_json": str(args.classes_json.resolve()),
            "classes_txt": str(args.classes_txt.resolve()),
            "classes_sha256": classes_sha,
            "classes": classes,
        },
        "totals": totals,
        "per_class": per_class,
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 68)
    print("Dataset preparation complete.")
    print(f"  Valid images       : {totals['valid_images']:,} / {totals['total_seen']:,}")
    print(f"  Empty / unreadable : {totals['empty_files']:,} / {totals['unreadable_files']:,}")
    print(f"  MediaPipe detected : {totals['mediapipe_detected']:,}")
    print(f"  Zero-hand (total)  : {totals['mediapipe_zero_hand']:,} (includes 'nothing')")
    print(f"  Skipped (no hand)  : {totals['skipped_no_hand_non_nothing']:,} (non-'nothing')")
    print(f"  CNN crops written  : {totals['cnn_written']:,}")
    print(f"  YOLO pairs written : {totals['yolo_written']:,} (background={totals['yolo_background_written']:,})")
    print(f"  Report saved       : {args.report_json}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
