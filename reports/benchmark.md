# ASL Alphabet Recognition — Model Benchmark

- **Generated (UTC):** `2027-01-01T03:41:29.626621+00:00`
- **Canonical classes:** `29` (SHA-256: `084fae3f3626f400...`)
- **Class-order alignment:** **MATCH (available model artifacts share the canonical fingerprint)**
- **Timing protocol:** batch=1, warmup=`10`, timed runs=`50`, device=`cpu`

## Quality and Model-Only Timing

| Metric | CNN classifier | Landmark classifier | YOLOv5 detector |
| :--- | :---: | :---: | :---: |
| **Quality** | Accuracy 0.9839; macro F1 0.9827 | Accuracy 0.9932; macro F1 0.9922 | mAP@0.5 0.0000; mAP@0.5:0.95 0.0000 |
| **Test Samples / Classes** | 681 / 29 | 6609 / 28 | 227 images / 29 |
| **Secondary Quality** | Loss 0.0541 | ECE 0.0031 | P 0.0000 / R 0.0000 |
| **Checkpoint Size** | 14.44 MB | 2.32 MB | 13.77 MB |
| **Mean Model Latency** | 60.81 ms | 0.80 ms | 81.59 ms |
| **Median / p95 Latency** | 58.86 ms / 72.15 ms | 0.76 ms / 1.01 ms | 80.64 ms / 90.38 ms |
| **Throughput (model only)** | 16.44 FPS | 1254.08 FPS | 12.26 FPS |
| **Training Time** | 48206.8 s | 298.5 s | 804.1 s |

## Interpretation Notes

- **Pipeline scope:** These are model-only timings. Webcam FPS also includes camera capture, MediaPipe processing, feature or crop preparation, overlays, and display. The landmark timing uses precomputed features, so it excludes MediaPipe.
- **Single-stage vs two-stage:** YOLOv5 localizes and classifies the hand in a single forward pass without needing MediaPipe at inference time.
- **Metric comparability:** CNN and landmark accuracy measure different classifier inputs; YOLO mAP measures detection and is not directly comparable. The landmark classifier has 28 outputs and excludes `nothing`; CNN has 29 classes. Test sample counts are shown to expose coverage differences.
- **Zero cloud dependency:** All weights, metrics, and timing probes run 100% locally.
