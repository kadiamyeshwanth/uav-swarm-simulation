# Model weights

Weight files are not stored in git. Expected files:

| File | Source | Used for |
|---|---|---|
| `yolov3u.pt` | Ultralytics release assets (`YOLO("yolov3u.pt")` downloads it) | YOLOv3 person detection (as in the papers) |
| `yolov8n.pt`, `yolov8s.pt` | Ultralytics release assets | YOLOv8 comparison |

Fine-tuned weights produced by the project are written to `<output root>/checkpoints/`.
