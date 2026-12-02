# Icon detector benchmark (Apple M2 Pro, LRW04255XQ.tld)

2026-12-01 19:54, power: AC, git acc6007, weights f5f2e9c, torch 2.15.0 (8 threads at inference), onnxruntime 1.32.0.

Detector stage only, CPU, 150 labeled test screenshots at 1280 px; gold = hand labels.

| Detector | Size | CPU ms (median) | CPU ms (p90) | Gold mAP@0.5 | Gold mAP@0.5:0.95 |
|---|---|---|---|---|---|
| YOLO11-m, PyTorch FP32 (baseline) | 40.6 MB | 244.1 | 276.2 | 0.523 | 0.273 |
| YOLO11-m, ONNX FP32 | 80.2 MB | 594.7 | 831.7 | 0.523 | 0.273 |
| Pruned YOLO11-m, ONNX INT8 | 11.2 MB | 153.3 | 164.3 | 0.573 | 0.316 |
| Distilled YOLO11-s, ONNX INT8 | 10.1 MB | 112.6 | 145.3 | 0.192 | 0.099 |
