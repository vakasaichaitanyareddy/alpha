"""Interactive local webcam collector for custom ASL landmark calibration data.

Captures normalized 21-point MediaPipe (x, y, z) landmarks (63 dims) AND
scale-invariant geometric features (110 dims) into:
  E:\\alpha\\data\\landmarks\\custom_calib.npz

Supports all canonical sign classes (A-Z, del, space) PLUS an explicit
`unknown` class for open palms / casual resting / non-ASL hand poses.
Appends cleanly across multiple sessions and signers (`--signer`).

Controls:
  SPACE        Hold to record continuously (~15 FPS)
  c            Trigger a 20-frame burst recording (~15 FPS)
  ] / [        Cycle next / previous class label
  0            Jump directly to 'unknown' class (non-ASL / open palm)
  q / ESC      Save and exit cleanly

ZERO external APIs or cloud inference calls.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from scripts.extract_landmarks import (  # noqa: E402
    build_features_batch,
    normalize_landmarks_3d,
)
from scripts.prepare_dataset import landmarks_to_normalized_box  # noqa: E402

DEFAULT_CALIB_NPZ: Path = config.DATA_DIR / "landmarks" / "custom_calib.npz"


def build_collector_labels(canonical_classes: List[str]) -> List[str]:
    """Return collectible labels: A-Z, del, space, plus explicit 'unknown'."""
    labels = [c for c in canonical_classes if c.lower() != "nothing"]
    if "unknown" not in labels:
        labels.append("unknown")
    return labels


def load_existing_calib(path: Path) -> Tuple[List[np.ndarray], List[np.ndarray], List[str], List[str]]:
    if not path.exists():
        return [], [], [], []
    data = np.load(path, allow_pickle=True)
    x_list = [row.astype(np.float32) for row in data["X"]]
    xr_list = [row.astype(np.float32) for row in data["X_raw"]]
    labels = [str(v) for v in data["label_names"]]
    if "signer_ids" in data.files:
        signers = [str(v) for v in data["signer_ids"]]
    else:
        signers = ["unknown_signer"] * len(labels)
    return x_list, xr_list, labels, signers


def save_calib(
    path: Path,
    x_list: List[np.ndarray],
    xr_list: List[np.ndarray],
    labels: List[str],
    signers: List[str],
    feature_mode: str,
    canonical_sha: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    feature_dim = int(x_list[0].shape[0]) if x_list else (110 if feature_mode == "geo" else 63)
    X = np.stack(x_list, axis=0).astype(np.float32) if x_list else np.zeros((0, feature_dim), dtype=np.float32)
    X_raw = np.stack(xr_list, axis=0).astype(np.float32) if xr_list else np.zeros((0, 63), dtype=np.float32)
    np.savez_compressed(
        path,
        X=X,
        X_raw=X_raw,
        label_names=np.array(labels, dtype=object),
        signer_ids=np.array(signers, dtype=object),
        feature_mode=np.array(feature_mode),
        feature_dim=np.array(feature_dim),
        classes_sha256=np.array(canonical_sha),
    )


def draw_collector_hud(
    frame,
    active_label: str,
    active_count: int,
    total_count: int,
    signer: str,
    hand_detected: bool,
    recording: bool,
    burst_left: int,
    fps: float,
    box_px: Optional[Tuple[int, int, int, int]],
) -> None:
    import cv2

    if box_px is not None:
        x1, y1, x2, y2 = box_px
        color = (0, 60, 255) if recording else (0, 220, 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    _h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 98), (20, 20, 20), -1)

    rec_tag = f"  [REC {burst_left}]" if burst_left > 0 else ("  [REC]" if recording else "")
    cv2.putText(
        frame,
        f"Class: {active_label} (count: {active_count} | total: {total_count}){rec_tag}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 120, 255) if recording else (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    status_text = "HAND: DETECTED" if hand_detected else "HAND: NONE"
    status_color = (0, 220, 100) if hand_detected else (0, 60, 255)
    (tw, _th), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
    cv2.putText(
        frame,
        status_text,
        (max(12, w - tw - 12), 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        status_color,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        f"Signer: {signer}  |  FPS: {fps:.1f}",
        (12, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Hold [SPACE]: rec | [c]: 20-burst | [/]: class | [0]: unknown | [q]/ESC: save&quit",
        (12, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (185, 185, 185),
        1,
        cv2.LINE_AA,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect custom webcam MediaPipe landmarks for ASL calibration.",
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_CALIB_NPZ)
    parser.add_argument("--label", type=str, default="unknown", help="Initial class label (e.g. A, B, del, space, unknown).")
    parser.add_argument("--signer", type=str, default="signer1", help="Tag identifying the person/session.")
    parser.add_argument("--features", choices=("geo", "raw63"), default="geo")
    parser.add_argument("--target-fps", type=float, default=15.0, help="Sampling rate while recording.")
    parser.add_argument("--burst-count", type=int, default=20, help="Frames captured when pressing 'c'.")
    parser.add_argument("--min-det-conf", type=float, default=0.3)
    parser.add_argument("--min-track-conf", type=float, default=0.3)
    parser.add_argument("--mirror", action="store_true", help="Horizontally flip webcam preview.")
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    canonical_classes, canonical_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    labels_list = build_collector_labels(canonical_classes)

    init_label = args.label
    if init_label not in labels_list:
        raise ValueError(f"Invalid --label '{init_label}'. Valid: {labels_list}")
    cur_idx = labels_list.index(init_label)

    x_list, xr_list, recorded_labels, recorded_signers = load_existing_calib(args.output)
    counts = Counter(recorded_labels)
    print(f"[CALIB] Loaded {len(recorded_labels)} existing samples from {args.output}")
    if counts:
        print(f"[CALIB] Existing per-class counts: {dict(sorted(counts.items()))}")

    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    joint_spec = mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=3)
    bone_spec = mp_drawing.DrawingSpec(color=(0, 220, 100), thickness=2)

    min_interval = 1.0 / max(args.target_fps, 1.0)
    last_capture_t = 0.0
    burst_left = 0
    last_space_t = 0.0  # OpenCV waitKey emits repeats while SPACE is held down
    prev_t = time.perf_counter()
    fps_ema = 0.0
    new_samples = 0

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=args.min_det_conf,
            min_tracking_confidence=args.min_track_conf,
        ) as hands:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[WARN] Failed to grab frame; saving and exiting.")
                    break
                if args.mirror:
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                now = time.perf_counter()
                inst_fps = 1.0 / max(now - prev_t, 1e-6)
                prev_t = now
                fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

                hand_detected = bool(res.multi_hand_landmarks)
                box_px: Optional[Tuple[int, int, int, int]] = None
                space_held = (now - last_space_t) < 0.25
                is_recording = space_held or (burst_left > 0)
                active_label = labels_list[cur_idx]

                if hand_detected:
                    hand_landmarks = res.multi_hand_landmarks[0]
                    lms = hand_landmarks.landmark
                    x_min, y_min, x_max, y_max = landmarks_to_normalized_box(lms, margin=config.CROP_MARGIN)
                    box_px = (
                        int(round(x_min * w)),
                        int(round(y_min * h)),
                        int(round(x_max * w)),
                        int(round(y_max * h)),
                    )

                    if is_recording and (now - last_capture_t) >= min_interval:
                        coords_3d = normalize_landmarks_3d(lms, img_w=float(w), img_h=float(h))
                        feat = build_features_batch(coords_3d[np.newaxis, :, :], mode=args.features)[0]
                        x_list.append(feat)
                        xr_list.append(coords_3d.reshape(-1).astype(np.float32))
                        recorded_labels.append(active_label)
                        recorded_signers.append(args.signer)
                        counts[active_label] += 1
                        new_samples += 1
                        last_capture_t = now
                        if burst_left > 0:
                            burst_left -= 1

                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS, joint_spec, bone_spec
                    )

                draw_collector_hud(
                    frame,
                    active_label=active_label,
                    active_count=counts[active_label],
                    total_count=len(recorded_labels),
                    signer=args.signer,
                    hand_detected=hand_detected,
                    recording=is_recording,
                    burst_left=burst_left,
                    fps=fps_ema,
                    box_px=box_px,
                )
                cv2.imshow("ASL Landmark Collector - Local Calibration", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    last_space_t = time.perf_counter()
                elif key == ord("c"):
                    burst_left = args.burst_count
                elif key == ord("]"):
                    cur_idx = (cur_idx + 1) % len(labels_list)
                    burst_left = 0
                elif key == ord("["):
                    cur_idx = (cur_idx - 1) % len(labels_list)
                    burst_left = 0
                elif key == ord("0"):
                    cur_idx = labels_list.index("unknown")
                    burst_left = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        save_calib(
            args.output,
            x_list,
            xr_list,
            recorded_labels,
            recorded_signers,
            feature_mode=args.features,
            canonical_sha=canonical_sha,
        )
        print(f"[SAVED] +{new_samples} new samples (total={len(recorded_labels)}) -> {args.output}")
        print(f"[COUNTS] {dict(sorted(Counter(recorded_labels).items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
