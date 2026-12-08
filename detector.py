"""Model loading and inference helpers for the PPE detection Streamlit app."""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from ultralytics import YOLO

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "best.pt"
DETECTION_COLUMNS = ["Object", "Confidence", "x1", "y1", "x2", "y2"]


@dataclass
class DetectionResult:
    annotated: Image.Image      # RGB image with boxes, labels and confidences drawn
    detections: pd.DataFrame    # one row per detected object
    inference_ms: float         # end-to-end prediction time

    @property
    def count(self) -> int:
        return len(self.detections)

    def counts_by_class(self) -> pd.Series:
        return self.detections["Object"].value_counts()


def load_model(weights: str | Path = WEIGHTS_PATH) -> YOLO:
    """Load the fine-tuned YOLO11n weights (best.pt)."""
    weights = Path(weights)
    if not weights.exists():
        raise FileNotFoundError(f"Fine-tuned weights not found at {weights}. Copy best.pt into weights/.")
    return YOLO(str(weights))


def prepare_image(file) -> Image.Image:
    """Open an uploaded file, apply EXIF orientation and convert to RGB."""
    image = Image.open(file)
    image = ImageOps.exif_transpose(image)
    return image.convert("RGB")


def detect(model: YOLO, image: Image.Image, conf: float = 0.25, iou: float = 0.45,
           imgsz: int = 640, device=None) -> DetectionResult:
    """Run detection and return the annotated image plus a table of detections."""
    start = time.perf_counter()
    result = model.predict(image, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    annotated = Image.fromarray(np.ascontiguousarray(result.plot()[..., ::-1]))  # BGR → RGB

    boxes = result.boxes
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy().round().astype(int)
        df = pd.DataFrame({
            "Object": [result.names[int(c)] for c in boxes.cls.cpu().numpy()],
            "Confidence": boxes.conf.cpu().numpy().round(3),
            "x1": xyxy[:, 0], "y1": xyxy[:, 1], "x2": xyxy[:, 2], "y2": xyxy[:, 3],
        }).sort_values("Confidence", ascending=False, ignore_index=True)
    else:
        df = pd.DataFrame(columns=DETECTION_COLUMNS)
    return DetectionResult(annotated=annotated, detections=df, inference_ms=elapsed_ms)


def to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
