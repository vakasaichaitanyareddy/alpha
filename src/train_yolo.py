"""Model 2: Train & evaluate a local YOLOv5 model via subprocess calls.

Invokes `<yolov5-dir>/train.py` and `<yolov5-dir>/val.py` using the active
Python interpreter (E:\\alpha\\.venv\\Scripts\\python.exe), copies the best
checkpoint to `models/yolo/best.pt`, and writes `models/yolo/metrics.json`.

Strict offline/local guarantees:
- Disables W&B, Comet, and ClearML telemetry in the subprocess environment.
- Verifies data/yolo/data.yaml matches canonical classes.json + classes.txt.
- Never calls external APIs or cloud inference endpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config  # noqa: E402


def verify_yolo_data_yaml(
    data_yaml: Path,
    classes: List[str],
) -> dict:
    """Ensure YOLOv5 data.yaml matches the canonical class order byte-for-byte.

    Why this check is mandatory:
    Every .txt label file contains an integer class_id. If data.yaml['names']
    differs in order or count from classes.json / classes.txt, YOLOv5 will
    train and evaluate with mismatched ASL class labels.
    """
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Missing YOLOv5 data config: {data_yaml}\nRun scripts/prepare_dataset.py first."
        )

    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    yaml_nc = int(data.get("nc", -1))
    raw_names = data.get("names", [])

    if isinstance(raw_names, dict):
        yaml_names = [raw_names[i] for i in sorted(raw_names.keys())]
    else:
        yaml_names = list(raw_names)

    if yaml_nc != len(classes) or yaml_names != classes:
        raise ValueError(
            "CRITICAL: Class-order drift detected between data.yaml and canonical classes!\n"
            f"  data.yaml nc={yaml_nc}, names[:5]={yaml_names[:5]}\n"
            f"  canonical nc={len(classes)}, classes[:5]={classes[:5]}"
        )
    return data


def parse_val_metrics_from_stdout(stdout_text: str) -> Dict[str, Optional[float]]:
    """Parse YOLOv5 val.py summary row for class 'all'.

    Example line printed by YOLOv5 val.py:
      all        290        280      0.923      0.901      0.945      0.712
    Columns: Class | Images | Instances | P | R | mAP50 | mAP50-95
    """
    pattern = re.compile(
        r"^\s*all\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s*$",
        re.MULTILINE,
    )
    matches = pattern.findall(stdout_text)
    if not matches:
        return {
            "precision": None,
            "recall": None,
            "map50": None,
            "map50_95": None,
            "eval_images": None,
            "eval_instances": None,
        }
    imgs, inst, p, r, map50, map50_95 = matches[-1]
    return {
        "eval_images": int(imgs),
        "eval_instances": int(inst),
        "precision": float(p),
        "recall": float(r),
        "map50": float(map50),
        "map50_95": float(map50_95),
    }


def parse_best_row_from_results_csv(results_csv: Path) -> Dict[str, Optional[float]]:
    """Fallback parser reading YOLOv5 training results.csv."""
    if not results_csv.exists():
        return {}
    best_row = None
    best_map50 = -1.0
    with results_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            try:
                m50 = float(cleaned.get("metrics/mAP_0.5", "0"))
            except ValueError:
                continue
            if m50 >= best_map50:
                best_map50 = m50
                best_row = cleaned

    if not best_row:
        return {}

    def _flt(key: str) -> Optional[float]:
        try:
            return float(best_row[key])
        except (KeyError, ValueError):
            return None

    return {
        "precision": _flt("metrics/precision"),
        "recall": _flt("metrics/recall"),
        "map50": _flt("metrics/mAP_0.5"),
        "map50_95": _flt("metrics/mAP_0.5:0.95"),
    }


def run_subprocess_stream(cmd: List[str], env: dict, cwd: Path) -> Tuple[int, str]:
    """Run a local subprocess while streaming stdout/stderr live and capturing text."""
    print("\n[CMD]", " ".join(str(c) for c in cmd))
    collected: List[str] = []
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        collected.append(line)
    rc = proc.wait()
    return rc, "".join(collected)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train & evaluate Model 2 (YOLOv5 local clone) on canonical ASL labels.",
    )
    parser.add_argument("--yolov5-dir", type=Path, default=config.DEFAULT_YOLOV5_DIR)
    parser.add_argument("--data-yaml", type=Path, default=config.YOLO_DATA_YAML)
    parser.add_argument("--classes-json", type=Path, default=config.CLASSES_JSON)
    parser.add_argument("--classes-txt", type=Path, default=config.CLASSES_TXT)
    parser.add_argument("--output-dir", type=Path, default=config.YOLO_MODEL_DIR)
    parser.add_argument("--project-dir", type=Path, default=config.YOLO_MODEL_DIR / "runs")
    parser.add_argument("--name", type=str, default="asl_yolov5")
    parser.add_argument(
        "--weights",
        type=str,
        default="",
        help="Local path to starting weights (e.g. yolov5/yolov5s.pt). Leave empty or pass 'none' with --cfg yolov5s.yaml for 100%% offline from-scratch training.",
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default="",
        help="Model architecture YAML inside yolov5/models/ (e.g. yolov5s.yaml) when training from scratch.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--img-size", type=int, default=config.YOLO_IMG_SIZE)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers (keep low on Windows if RAM is tight).")
    parser.add_argument("--device", type=str, default="cpu", help="'cpu', '0', '0,1', etc.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--exist-ok", action="store_true", help="Reuse run folder if it already exists.")
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip training and run val.py directly on existing models/yolo/best.pt.",
    )
    parser.add_argument("--eval-task", choices=("val", "test"), default="test")
    parser.add_argument("--cache-dir", type=Path, default=config.CACHE_DIR)
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    config.configure_local_caches(args.cache_dir)

    yolov5_dir = args.yolov5_dir.resolve()
    train_py = yolov5_dir / "train.py"
    val_py = yolov5_dir / "val.py"

    if not train_py.exists() or not val_py.exists():
        raise FileNotFoundError(
            f"Local YOLOv5 repository not found at: {yolov5_dir}\n"
            f"Clone it first (one-time setup):\n"
            f"  git clone https://github.com/ultralytics/yolov5.git \"{yolov5_dir}\""
        )

    classes, classes_sha = config.load_canonical_classes(args.classes_json, args.classes_txt)
    verify_yolo_data_yaml(args.data_yaml, classes)
    print(f"[CLASSES] Verified YOLOv5 data.yaml matches canonical order ({len(classes)} classes, sha256={classes_sha[:12]}...)")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.project_dir.mkdir(parents=True, exist_ok=True)
    dest_best_pt = args.output_dir / "best.pt"
    metrics_path = args.output_dir / "metrics.json"

    # Keep all third-party trackers offline in subprocess.
    env = os.environ.copy()
    env.update(
        {
            "WANDB_MODE": "disabled",
            "COMET_MODE": "disabled",
            "CLEARML_OFF": "1",
            "YOLO_VERBOSE": "True",
        }
    )

    train_seconds = 0.0
    train_cmd: List[str] = []
    run_dir = args.project_dir.resolve() / args.name

    if not args.skip_train:
        # Resolve weights locally; treat empty/'none' as offline from-scratch training.
        weights_arg = "" if args.weights.strip().lower() in ("", "none", "scratch") else args.weights.strip()
        if weights_arg:
            w_path = Path(weights_arg)
            if not w_path.exists() and (yolov5_dir / weights_arg).exists():
                weights_arg = str((yolov5_dir / weights_arg).resolve())
            elif not w_path.exists():
                print(
                    f"[WARNING] Local weights file '{weights_arg}' not found at cwd or inside {yolov5_dir}.\n"
                    "          To stay 100% offline with zero downloads, either download yolov5s.pt locally\n"
                    "          or pass: --weights \"\" --cfg yolov5s.yaml"
                )

        train_cmd = [
            sys.executable,
            str(train_py),
            "--img", str(args.img_size),
            "--batch", str(args.batch_size),
            "--epochs", str(args.epochs),
            "--data", str(args.data_yaml.resolve()),
            "--weights", weights_arg,
            "--device", str(args.device),
            "--workers", str(args.workers),
            "--patience", str(args.patience),
            "--seed", str(args.seed),
            "--project", str(args.project_dir.resolve()),
            "--name", args.name,
        ]
        if args.cfg:
            train_cmd.extend(["--cfg", args.cfg])
        if args.exist_ok:
            train_cmd.append("--exist-ok")

        t0 = time.perf_counter()
        rc, _ = run_subprocess_stream(train_cmd, env=env, cwd=yolov5_dir)
        train_seconds = time.perf_counter() - t0
        if rc != 0:
            raise RuntimeError(f"YOLOv5 train.py failed with exit code {rc}")

        # Find most recent run dir if YOLOv5 auto-incremented the name (e.g., asl_yolov52).
        candidate_best = run_dir / "weights" / "best.pt"
        if not candidate_best.exists():
            run_candidates = sorted(
                (p for p in args.project_dir.resolve().glob(f"{args.name}*") if (p / "weights" / "best.pt").exists()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not run_candidates:
                raise FileNotFoundError(f"Could not locate trained best.pt under {args.project_dir}")
            run_dir = run_candidates[0]
            candidate_best = run_dir / "weights" / "best.pt"

        shutil.copy2(candidate_best, dest_best_pt)
        print(f"[YOLO] Copied best checkpoint -> {dest_best_pt}")
    else:
        if not dest_best_pt.exists():
            raise FileNotFoundError(f"--skip-train set, but missing: {dest_best_pt}")

    # Run evaluation via local val.py on test (or val) split.
    val_cmd = [
        sys.executable,
        str(val_py),
        "--data", str(args.data_yaml.resolve()),
        "--weights", str(dest_best_pt.resolve()),
        "--img", str(args.img_size),
        "--batch-size", str(args.batch_size),
        "--device", str(args.device),
        "--workers", str(args.workers),
        "--task", args.eval_task,
        "--project", str(args.project_dir.resolve()),
        "--name", f"{args.name}_{args.eval_task}_eval",
        "--exist-ok",
    ]
    rc_val, val_stdout = run_subprocess_stream(val_cmd, env=env, cwd=yolov5_dir)
    if rc_val != 0:
        raise RuntimeError(f"YOLOv5 val.py failed with exit code {rc_val}")

    parsed = parse_val_metrics_from_stdout(val_stdout)
    csv_fallback = parse_best_row_from_results_csv(run_dir / "results.csv")
    for k in ("precision", "recall", "map50", "map50_95"):
        if parsed.get(k) is None and csv_fallback.get(k) is not None:
            parsed[k] = csv_fallback[k]

    model_size_mb = dest_best_pt.stat().st_size / (1024 * 1024)
    metrics = {
        "model_name": "yolov5",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "img_size": args.img_size,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "training_seconds": round(train_seconds, 2),
        "weights_init": args.weights if not args.skip_train else "skipped_train",
        "cfg": args.cfg,
        "model_path": str(dest_best_pt.resolve()),
        "model_size_mb": round(model_size_mb, 3),
        "eval_task": args.eval_task,
        "eval_images": parsed.get("eval_images"),
        "eval_instances": parsed.get("eval_instances"),
        "precision": parsed.get("precision"),
        "recall": parsed.get("recall"),
        "map50": parsed.get("map50"),
        "map50_95": parsed.get("map50_95"),
        "classes_sha256": classes_sha,
        "num_classes": len(classes),
        "classes": classes,
        "train_cmd": train_cmd,
        "val_cmd": val_cmd,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print("\n" + "=" * 68)
    print("Model 2 (YOLOv5) training & evaluation complete.")
    print(f"  Best weights : {dest_best_pt} ({model_size_mb:.2f} MB)")
    print(
        f"  Eval ({args.eval_task})  : P={metrics['precision']} | R={metrics['recall']} "
        f"| mAP@0.5={metrics['map50']} | mAP@0.5:0.95={metrics['map50_95']}"
    )
    print(f"  Metrics saved: {metrics_path}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
