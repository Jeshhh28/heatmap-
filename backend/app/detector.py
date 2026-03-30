"""
YOLOv8 detector wrapper.
Downloads the requested model on first use (ultralytics handles caching).
"""
import cv2
import numpy as np
from pathlib import Path

# Colour palette per class index
PALETTE = [
    (0, 180, 255),   # cyan  – default
    (255, 107, 53),  # orange
    (0, 255, 157),   # green
    (167, 139, 250), # purple
    (251, 191, 36),  # yellow
    (255, 51, 85),   # red
    (34, 211, 238),  # sky
    (74, 222, 128),  # lime
]


class YOLODetector:
    def __init__(self, model_name: str = "yolov8n"):
        self.model      = None
        self.model_name = ""
        self.load_model(model_name)

    def load_model(self, model_name: str):
        if model_name == self.model_name and self.model is not None:
            return
        try:
            from ultralytics import YOLO
            self.model      = YOLO(f"{model_name}.pt")
            self.model_name = model_name
            print(f"[VisionAI] Loaded model: {model_name}")
        except ImportError:
            print("[VisionAI] ultralytics not installed – running in MOCK mode")
            self.model      = None
            self.model_name = model_name

    # ──────────────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray, conf: float = 0.5, iou: float = 0.45) -> list:
        """Return list of detection dicts."""
        if self.model is None:
            return self._mock_detections(frame)

        results = self.model(frame, conf=conf, iou=iou, verbose=False)[0]
        dets    = []
        for box in results.boxes:
            cls_id = int(box.cls[0])
            dets.append({
                "class":      results.names[cls_id],
                "class_id":   cls_id,
                "confidence": float(box.conf[0]),
                "bbox":       [int(x) for x in box.xyxy[0].tolist()],
            })
        return dets

    # ──────────────────────────────────────────────────────────────────────
    def draw_boxes(self, frame: np.ndarray, detections: list) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color           = PALETTE[det.get("class_id", 0) % len(PALETTE)]
            label           = f"{det['class']} {det['confidence']:.2f}"

            # Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)

            # Label text
            cv2.putText(frame, label, (x1 + 3, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (10, 10, 20), 1, cv2.LINE_AA)
        return frame

    # ──────────────────────────────────────────────────────────────────────
    def _mock_detections(self, frame: np.ndarray) -> list:
        """Deterministic fake detections used when ultralytics is absent."""
        h, w = frame.shape[:2]
        return [
            {"class": "person",  "class_id": 0, "confidence": 0.92,
             "bbox": [int(w*0.1), int(h*0.1), int(w*0.35), int(h*0.9)]},
            {"class": "car",     "class_id": 2, "confidence": 0.85,
             "bbox": [int(w*0.55), int(h*0.45), int(w*0.95), int(h*0.85)]},
        ]
