# ASL Alphabet Recognition — Model 1 (CNN) vs Model 2 (YOLOv5) Benchmark

- **Generated (UTC):** `2026-12-27T14:00:15.203195+00:00`
- **Canonical classes:** `29` (SHA-256: `084fae3f3626f400...`)
- **Class-order alignment:** **MATCH (CNN & YOLOv5 share identical canonical classes)**
- **Timing protocol:** batch=1, warmup=`10`, timed runs=`50`, device=`cpu`

## Side-by-Side Comparison

| Metric | Model 1: CNN (Keras + MediaPipe crop) | Model 2: YOLOv5 (PyTorch end-to-end) |
| :--- | :---: | :---: |
| **Primary Quality Metric** | Test Accuracy: 0.9839 | mAP@0.5: 0.0000 |
| **Secondary Quality Metrics** | Macro F1: 0.9827 / Loss: 0.0541 | P: 0.0000 / R: 0.0000 / mAP@0.5:0.95: 0.0000 |
| **Input Resolution** | 128x128 RGB crop | 320x320 letterboxed |
| **Checkpoint Size (MB)** | 14.44 MB | 13.77 MB |
| **Mean Latency (ms)** | 128.91 ms | 162.21 ms |
| **Median / p95 Latency (ms)** | 126.80 ms / 142.72 ms | 159.47 ms / 172.46 ms |
| **Throughput (FPS, model only)** | 7.76 FPS | 6.16 FPS |
| **Training Time (s)** | 48206.8 s | 804.1 s |

## Interpretation Notes

- **Pipeline scope:** CNN latency above measures the **classifier forward pass only**; during live webcam inference (`src/webcam_infer.py --model cnn`), MediaPipe Hands landmark detection adds per-frame overhead before cropping.
- **Single-stage vs two-stage:** YOLOv5 localizes and classifies the hand in a single forward pass without needing MediaPipe at inference time.
- **Metric comparability:** Classification **Test Accuracy** (CNN on hand-cropped images) and detection **mAP@0.5** (YOLOv5 on full images with localization IoU >= 0.5) measure slightly different tasks and should be weighed alongside live webcam robustness.
- **Zero cloud dependency:** All weights, metrics, and timing probes run 100% locally.
