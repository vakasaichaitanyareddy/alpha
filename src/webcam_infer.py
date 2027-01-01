"""Local real-time OpenCV webcam inference for ASL Alphabet Recognition.

Supports the trained models with zero external APIs or cloud calls:
  - `--model cnn`  : MediaPipe Hands bounding box -> 128x128 padded square crop -> Keras CNN
  - `--model yolo` : Local YOLOv5 checkpoint via DetectMultiBackend (no torch.hub remote calls)
  - `--model landmarks` : MediaPipe hand landmarks -> geometric features -> local ResNet-MLP

Features:
  - Bounding box, raw & rolling majority-voted label, confidence score, and live FPS overlay
  - Graceful handling when no hand is detected
  - Keyboard controls: `q` or `ESC` to quit, `r` to reset smoothing buffer
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402
from scripts.prepare_dataset import (  # noqa: E402
    crop_square_from_norm_box,
    landmarks_to_normalized_box,
)
from scripts.extract_landmarks import extract_landmark_features  # noqa: E402
from src.landmark_runtime import build_compiled_landmark_inference  # noqa: E402


class RollingMajorityVote:
    """Smooth frame-by-frame class predictions with a rolling majority vote."""

    def __init__(self, window: int = 7) -> None:
        self.buffer: Deque[str] = deque(maxlen=max(1, window))

    def update(self, label: Optional[str]) -> str:
        if label is not None:
            self.buffer.append(label)
        if not self.buffer:
            return "..."
        winner, _count = Counter(self.buffer).most_common(1)[0]
        return winner

    def reset(self) -> None:
        self.buffer.clear()


def draw_overlay(
    frame,
    box: Optional[Tuple[int, int, int, int]],
    smoothed_label: str,
    raw_label: str,
    conf: float,
    fps: float,
    model_name: str,
    hand_detected: Optional[bool] = None,
    top_k: Optional[List[Tuple[str, float]]] = None,
) -> None:
    """Render bounding box, tracking status badge, Top-3 probs, vote, and live FPS HUD."""
    import cv2

    show_cnn_debug = hand_detected is not None or top_k is not None
    banner_h = 92 if show_cnn_debug else 64

    if box is not None:
        x1, y1, x2, y2 = box
        is_uncertain = raw_label.startswith("UNCERTAIN") or raw_label.startswith("TRACKING") or raw_label.startswith("UNKNOWN")
        box_color = (0, 180, 255) if is_uncertain else (0, 220, 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        tag = f"{raw_label} ({conf * 100:.1f}%)"
        ty = max(banner_h + 18, y1 - 10)
        cv2.putText(
            frame,
            tag,
            (x1, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            box_color,
            2,
            cv2.LINE_AA,
        )

    # Top status banner.
    _h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, banner_h), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"{model_name.upper()} | Vote: {smoothed_label} | {conf * 100:.1f}% | FPS: {fps:.1f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    if hand_detected is not None:
        status_text = "HAND: DETECTED" if hand_detected else "HAND: NONE"
        status_color = (0, 220, 100) if hand_detected else (0, 60, 255)  # BGR: green / red
        (tw, _th), _ = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.putText(
            frame,
            status_text,
            (max(12, w - tw - 12), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            status_color,
            2,
            cv2.LINE_AA,
        )

    if show_cnn_debug:
        if top_k:
            top3_str = "  ".join(f"{i}. {lbl}: {p * 100:.0f}%" for i, (lbl, p) in enumerate(top_k, start=1))
            top3_line = f"Top-3: {top3_str}"
            top3_color = (255, 225, 120)
        else:
            top3_line = "Top-3: --"
            top3_color = (150, 150, 150)
        cv2.putText(
            frame,
            top3_line,
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            top3_color,
            1,
            cv2.LINE_AA,
        )
        keys_y = 80
    else:
        keys_y = 54

    cv2.putText(
        frame,
        "Keys: [q]/[ESC] quit  |  [r] reset vote buffer",
        (12, keys_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (185, 185, 185),
        1,
        cv2.LINE_AA,
    )


def run_cnn_loop(args, classes: List[str]) -> int:
    import cv2
    import mediapipe as mp
    import os

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    weights_path = args.weights or config.CNN_BEST_MODEL
    if not weights_path.exists():
        raise FileNotFoundError(f"CNN checkpoint not found: {weights_path}")

    print(f"[CNN] Loading local model: {weights_path}")
    model = tf.keras.models.load_model(weights_path)
    img_size = args.img_size or config.IMG_SIZE

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    smoother = RollingMajorityVote(args.smooth_window)
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    joint_spec = mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=3)
    bone_spec = mp_drawing.DrawingSpec(color=(0, 220, 100), thickness=2)
    prev_t = time.perf_counter()
    fps_ema = 0.0
    frames = 0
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
                    print("[WARN] Failed to grab webcam frame; exiting loop.")
                    break
                if args.mirror:
                    # Note: horizontal flip mirrors left/right ASL handedness.
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                box_px: Optional[Tuple[int, int, int, int]] = None
                raw_label = "No hand"
                conf = 0.0
                vote_label: Optional[str] = None
                hand_detected = bool(res.multi_hand_landmarks)
                top_k: List[Tuple[str, float]] = []
                top1_lbl_log: Optional[str] = None
                top1_conf_log = 0.0
                top2_lbl_log: Optional[str] = None
                top2_conf_log = 0.0
                margin_log = 0.0
                gate_reason = "no_hand"

                if hand_detected:
                    hand_landmarks = res.multi_hand_landmarks[0]
                    lms = hand_landmarks.landmark
                    x_min, y_min, x_max, y_max = landmarks_to_normalized_box(
                        lms, margin=args.crop_margin
                    )
                    box_px = (
                        int(round(x_min * w)),
                        int(round(y_min * h)),
                        int(round(x_max * w)),
                        int(round(y_max * h)),
                    )
                    # Crop BEFORE drawing the skeleton so landmark overlays never enter CNN input.
                    crop_bgr = crop_square_from_norm_box(
                        frame, x_min, y_min, x_max, y_max, img_size=img_size
                    )
                    if crop_bgr is not None:
                        # Convert BGR -> RGB and add batch dim: (1, 128, 128, 3) float32 [0, 255].
                        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
                        batch = np.expand_dims(crop_rgb, axis=0)
                        probs = model(batch, training=False).numpy()[0]
                        top_indices = np.argsort(probs)[::-1][:3]
                        top_k = [(classes[int(i)], float(probs[int(i)])) for i in top_indices]
                        cls_id = int(top_indices[0])
                        conf = float(probs[cls_id])
                        raw_label = classes[cls_id]
                        if conf >= args.conf_thresh:
                            vote_label = raw_label

                    # Draw full 21-landmark skeleton + finger bone connections on the display frame.
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        joint_spec,
                        bone_spec,
                    )

                smoothed = smoother.update(vote_label)

                now = time.perf_counter()
                inst_fps = 1.0 / max(now - prev_t, 1e-6)
                prev_t = now
                fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

                draw_overlay(
                    frame,
                    box_px,
                    smoothed,
                    raw_label,
                    conf,
                    fps_ema,
                    "cnn",
                    hand_detected=hand_detected,
                    top_k=top_k,
                )
                cv2.imshow("ASL Alphabet Recognition - Local Webcam", frame)

                frames += 1
                if args.max_frames > 0 and frames >= args.max_frames:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    smoother.reset()
                    candidate_label = None
                    candidate_streak = 0
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def run_landmarks_loop(args, classes: List[str]) -> int:
    """Model 3: Live MediaPipe 21-landmark geometric features -> ResNet-MLP."""
    import cv2
    import json
    import mediapipe as mp
    import os

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf

    weights_path = args.weights or config.LANDMARKS_BEST_MODEL
    meta_path = weights_path.parent / "feature_meta.json"
    if not weights_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Landmark MLP checkpoint or feature_meta.json missing:\n"
            f"  {weights_path}\n  {meta_path}\n"
            "Run `python -m scripts.extract_landmarks` and `python src\\train_landmarks.py` first."
        )

    expected_sha = config.compute_classes_sha256(classes)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("classes_sha256") != expected_sha:
        raise ValueError(
            "CRITICAL: feature_meta.json classes_sha256 differs from canonical classes.json!\n"
            f"  meta     : {meta.get('classes_sha256')}\n"
            f"  canonical: {expected_sha}"
        )

    feature_mode = str(meta["feature_mode"])
    feature_dim = int(meta["feature_dim"])
    model_classes = list(meta.get("model_classes", classes))
    temperature = float(meta.get("temperature", 1.0))
    feat_mean = np.asarray(meta["mean"], dtype=np.float32)
    feat_std = np.asarray(meta["std"], dtype=np.float32)
    if feat_mean.shape != (feature_dim,) or feat_std.shape != (feature_dim,):
        raise ValueError(f"feature_meta.json scaler shape mismatch for feature_dim={feature_dim}")

    print(
        f"[LANDMARKS] Loading {weights_path} (mode={feature_mode}, dim={feature_dim}, "
        f"classes={len(model_classes)}, T={temperature:.3f}, min_conf={args.min_conf}, "
        f"min_margin={args.min_margin}, stable_frames={args.stable_frames})"
    )
    model = tf.keras.models.load_model(weights_path)
    if int(model.input_shape[-1]) != feature_dim:
        raise ValueError(
            f"Model input dim ({model.input_shape[-1]}) != feature_meta.json dim ({feature_dim})"
        )

    infer_model, uses_logits = build_compiled_landmark_inference(model, feature_dim)

    def _calibrated_probs(x_batch: np.ndarray) -> np.ndarray:
        raw_out = infer_model(x_batch).numpy()[0]
        if uses_logits:
            logits = raw_out
        else:
            logits = np.log(np.clip(raw_out, 1e-7, 1.0))
        scaled = logits / max(temperature, 1e-4)
        scaled -= np.max(scaled)
        exp_v = np.exp(scaled)
        return exp_v / np.sum(exp_v)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")
    # Some camera backends honor this and stop queuing stale frames.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    smoother = RollingMajorityVote(args.smooth_window)
    candidate_label: Optional[str] = None
    candidate_streak = 0
    log_fp = None
    if args.log_jsonl is not None:
        args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        log_fp = args.log_jsonl.open("w", encoding="utf-8")
        print(f"[LOG] Recording per-frame JSONL diagnostics -> {args.log_jsonl}")
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    joint_spec = mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=3)
    bone_spec = mp_drawing.DrawingSpec(color=(0, 220, 100), thickness=2)
    prev_t = time.perf_counter()
    fps_ema = 0.0
    frames = 0
    video_writer = None
    if args.record_output is not None:
        args.record_output.parent.mkdir(parents=True, exist_ok=True)
        print(f"[VIDEO] Saving annotated webcam frames -> {args.record_output}")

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
                    print("[WARN] Failed to grab webcam frame; exiting loop.")
                    break
                if args.mirror:
                    # Mirror augmentation was trained in ResNet-MLP so both hands generalize.
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                box_px: Optional[Tuple[int, int, int, int]] = None
                raw_label = "No hand"
                conf = 0.0
                vote_label: Optional[str] = None
                hand_detected = bool(res.multi_hand_landmarks)
                top_k: List[Tuple[str, float]] = []
                top1_lbl_log: Optional[str] = None
                top1_conf_log = 0.0
                top2_lbl_log: Optional[str] = None
                top2_conf_log = 0.0
                margin_log = 0.0
                gate_reason = "no_hand"

                if hand_detected:
                    hand_landmarks = res.multi_hand_landmarks[0]
                    lms = hand_landmarks.landmark
                    x_min, y_min, x_max, y_max = landmarks_to_normalized_box(
                        lms, margin=args.crop_margin
                    )
                    box_px = (
                        int(round(x_min * w)),
                        int(round(y_min * h)),
                        int(round(x_max * w)),
                        int(round(y_max * h)),
                    )

                    # Aspect-ratio-correct geometric features + train z-score scaler + temp scaling.
                    vec = extract_landmark_features(
                        lms,
                        mode=feature_mode,
                        img_w=float(w),
                        img_h=float(h),
                    )
                    assert vec.shape == (feature_dim,), f"Feature shape mismatch: {vec.shape}"
                    vec_s = (vec - feat_mean) / feat_std
                    probs = _calibrated_probs(np.expand_dims(vec_s, axis=0))

                    top_indices = np.argpartition(probs, -min(3, len(probs)))[-min(3, len(probs)):]
                    top_indices = top_indices[np.argsort(probs[top_indices])[::-1]]
                    top_k = [(model_classes[int(i)], float(probs[int(i)])) for i in top_indices]
                    top1_lbl, top1_conf = top_k[0]
                    top2_lbl = top_k[1][0] if len(top_k) > 1 else None
                    top2_conf = top_k[1][1] if len(top_k) > 1 else 0.0
                    margin = top1_conf - top2_conf
                    conf = top1_conf
                    top1_lbl_log, top1_conf_log = top1_lbl, top1_conf
                    top2_lbl_log, top2_conf_log = top2_lbl, top2_conf
                    margin_log = margin

                    if top1_conf < args.min_conf:
                        candidate_label = None
                        candidate_streak = 0
                        raw_label = f"UNCERTAIN ({top1_lbl}?)"
                        vote_label = "PENDING"
                        gate_reason = "low_conf"
                    elif margin < args.min_margin:
                        candidate_label = None
                        candidate_streak = 0
                        raw_label = f"UNCERTAIN ({top1_lbl}?)"
                        vote_label = "PENDING"
                        gate_reason = "low_margin"
                    elif top1_lbl == "unknown":
                        candidate_label = None
                        candidate_streak = 0
                        raw_label = "UNKNOWN (non-ASL)"
                        vote_label = "UNKNOWN"
                        gate_reason = "unknown_class"
                    else:
                        if top1_lbl == candidate_label:
                            candidate_streak += 1
                        else:
                            candidate_label = top1_lbl
                            candidate_streak = 1

                        if candidate_streak >= max(1, args.stable_frames):
                            raw_label = top1_lbl
                            vote_label = top1_lbl
                            gate_reason = "accepted"
                        else:
                            raw_label = f"TRACKING ({top1_lbl} {candidate_streak}/{args.stable_frames})"
                            vote_label = "PENDING"
                            gate_reason = "tracking"

                    if not args.no_draw_landmarks:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            joint_spec,
                            bone_spec,
                        )
                else:
                    candidate_label = None
                    candidate_streak = 0
                    vote_label = "NONE"

                smoothed = smoother.update(vote_label)

                now = time.perf_counter()
                inst_fps = 1.0 / max(now - prev_t, 1e-6)
                prev_t = now
                fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

                if log_fp is not None:
                    import json as _json
                    log_fp.write(
                        _json.dumps(
                            {
                                "frame": frames,
                                "ts": round(time.time(), 3),
                                "hand_detected": hand_detected,
                                "top1": top1_lbl_log,
                                "top1_conf": round(top1_conf_log, 4),
                                "top2": top2_lbl_log,
                                "top2_conf": round(top2_conf_log, 4),
                                "margin": round(margin_log, 4),
                                "temperature_t": round(temperature, 5),
                                "gate_reason": gate_reason,
                                "stable_count": candidate_streak,
                                "vote": smoothed,
                                "raw_label": raw_label,
                                "fps": round(fps_ema, 2),
                            }
                        )
                        + "\n"
                    )

                draw_overlay(
                    frame,
                    box_px,
                    smoothed,
                    raw_label,
                    conf,
                    fps_ema,
                    "landmarks",
                    hand_detected=hand_detected,
                    top_k=top_k,
                )
                if args.record_output is not None:
                    if video_writer is None:
                        source_fps = cap.get(cv2.CAP_PROP_FPS)
                        record_fps = source_fps if 5 <= source_fps <= 60 else 25.0
                        height, width = frame.shape[:2]
                        video_writer = cv2.VideoWriter(
                            str(args.record_output),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            record_fps,
                            (width, height),
                        )
                        if not video_writer.isOpened():
                            raise RuntimeError(f"Could not create video file: {args.record_output}")
                    video_writer.write(frame)
                cv2.imshow("ASL Alphabet Recognition - Local Webcam", frame)

                frames += 1
                if args.max_frames > 0 and frames >= args.max_frames:
                    break

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    smoother.reset()
                    candidate_label = None
                    candidate_streak = 0
    finally:
        if video_writer is not None:
            video_writer.release()
        if log_fp is not None:
            log_fp.close()
        cap.release()
        cv2.destroyAllWindows()
    return 0


def run_yolo_loop(args, classes: List[str]) -> int:
    import cv2
    import torch

    weights_path = args.weights or config.YOLO_BEST_MODEL
    if not weights_path.exists():
        raise FileNotFoundError(f"YOLOv5 checkpoint not found: {weights_path}")

    yolov5_dir = args.yolov5_dir.resolve()
    if not (yolov5_dir / "models" / "common.py").exists():
        raise FileNotFoundError(
            f"Local YOLOv5 repository not found at: {yolov5_dir}\n"
            f"Clone it first: git clone https://github.com/ultralytics/yolov5.git \"{yolov5_dir}\""
        )

    if str(yolov5_dir) not in sys.path:
        sys.path.insert(0, str(yolov5_dir))

    from models.common import DetectMultiBackend  # type: ignore
    from utils.augmentations import letterbox  # type: ignore
    from utils.general import non_max_suppression, scale_boxes  # type: ignore
    from utils.torch_utils import select_device  # type: ignore

    pt_device = select_device("" if args.device == "auto" else args.device)
    print(f"[YOLO] Loading local checkpoint: {weights_path} on {pt_device}")
    model = DetectMultiBackend(str(weights_path), device=pt_device, fp16=False)
    stride = int(model.stride)
    img_size = args.img_size or config.YOLO_IMG_SIZE

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}.")

    smoother = RollingMajorityVote(args.smooth_window)
    prev_t = time.perf_counter()
    fps_ema = 0.0
    frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Failed to grab webcam frame; exiting loop.")
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)

            # Preprocess frame: letterbox -> CHW RGB float32 [0, 1] -> (1, 3, H, W).
            im = letterbox(frame, img_size, stride=stride, auto=True)[0]
            im_t = im.transpose((2, 0, 1))[::-1]
            im_t = np.ascontiguousarray(im_t)
            tensor = torch.from_numpy(im_t).to(pt_device).float() / 255.0
            tensor = tensor.unsqueeze(0)

            with torch.no_grad():
                pred = model(tensor)
                det = non_max_suppression(
                    pred,
                    conf_thres=args.conf_thresh,
                    iou_thres=args.iou_thresh,
                    max_det=5,
                )[0]

            box_px: Optional[Tuple[int, int, int, int]] = None
            raw_label = "No hand"
            conf = 0.0
            vote_label: Optional[str] = None

            if det is not None and len(det):
                det[:, :4] = scale_boxes(tensor.shape[2:], det[:, :4], frame.shape).round()
                # Pick highest-confidence detection as primary sign prediction.
                best_idx = int(torch.argmax(det[:, 4]).item())
                x1, y1, x2, y2, best_conf, best_cls = det[best_idx].tolist()
                cls_id = int(best_cls)
                conf = float(best_conf)
                raw_label = classes[cls_id] if 0 <= cls_id < len(classes) else f"id_{cls_id}"
                box_px = (int(x1), int(y1), int(x2), int(y2))
                vote_label = raw_label

                # Draw any secondary detections lightly for visibility.
                for i, row in enumerate(det.tolist()):
                    if i == best_idx:
                        continue
                    sx1, sy1, sx2, sy2, sconf, scls = row
                    sname = classes[int(scls)] if 0 <= int(scls) < len(classes) else f"id_{int(scls)}"
                    cv2.rectangle(frame, (int(sx1), int(sy1)), (int(sx2), int(sy2)), (255, 180, 0), 1)
                    cv2.putText(
                        frame,
                        f"{sname} {sconf * 100:.0f}%",
                        (int(sx1), max(20, int(sy1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 180, 0),
                        1,
                        cv2.LINE_AA,
                    )

            smoothed = smoother.update(vote_label)

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps_ema = inst_fps if fps_ema == 0.0 else 0.85 * fps_ema + 0.15 * inst_fps

            draw_overlay(frame, box_px, smoothed, raw_label, conf, fps_ema, "yolo")
            cv2.imshow("ASL Alphabet Recognition - Local Webcam", frame)

            frames += 1
            if args.max_frames > 0 and frames >= args.max_frames:
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                smoother.reset()
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Local OpenCV webcam inference for ASL Alphabet Recognition (CNN or YOLOv5).",
    )
    parser.add_argument("--model", choices=("cnn", "yolo", "landmarks"), required=True)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0).")
    parser.add_argument("--smooth-window", type=int, default=7, help="Rolling majority-vote window size.")
    parser.add_argument("--conf-thresh", type=float, default=0.35, help="Minimum confidence threshold.")
    parser.add_argument("--iou-thresh", type=float, default=0.45, help="NMS IoU threshold (YOLO mode).")
    parser.add_argument("--min-conf", type=float, default=0.55, help="Minimum top-1 confidence for landmark vote (default: 0.55).")
    parser.add_argument("--min-margin", type=float, default=0.15, help="Minimum (top1 - top2) confidence gap for landmark vote (default: 0.15).")
    parser.add_argument("--stable-frames", type=int, default=4, help="Consecutive matching frames required before committing a vote (default: 4).")
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional path to write per-frame JSONL diagnostic telemetry (landmarks mode).")
    parser.add_argument("--min-det-conf", type=float, default=0.3, help="MediaPipe detection confidence (CNN mode, default: 0.3).")
    parser.add_argument("--min-track-conf", type=float, default=0.3, help="MediaPipe tracking confidence (CNN mode, default: 0.3).")
    parser.add_argument("--crop-margin", type=float, default=config.CROP_MARGIN)
    parser.add_argument("--img-size", type=int, default=0, help="Override input size (default: 128 CNN, 416 YOLO).")
    parser.add_argument("--weights", type=Path, default=None, help="Optional checkpoint path override.")
    parser.add_argument("--yolov5-dir", type=Path, default=config.DEFAULT_YOLOV5_DIR)
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="auto")
    parser.add_argument("--mirror", action="store_true", help="Horizontally flip webcam frame (note: mirrors ASL handedness).")
    parser.add_argument("--no-draw-landmarks", action="store_true", help="Skip drawing the 21-point skeleton overlay to reduce display overhead.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run until q/ESC).")
    parser.add_argument("--record-output", type=Path, default=None, help="Save annotated landmark webcam frames as MP4 (landmarks model only).")
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.record_output is not None and args.model != "landmarks":
        raise SystemExit("--record-output is supported with --model landmarks only.")
    config.configure_local_caches(args.cache_dir)

    classes, classes_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    print(f"[CLASSES] Loaded {len(classes)} canonical classes (sha256={classes_sha[:12]}...)")

    if args.model == "cnn":
        return run_cnn_loop(args, classes)
    if args.model == "landmarks":
        return run_landmarks_loop(args, classes)
    return run_yolo_loop(args, classes)


if __name__ == "__main__":
    raise SystemExit(main())
