"""Shared inference helpers used by detect.py and app.py."""
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

from src.classes import COLORS, SEVERITY_WEIGHT

_models = {}


def load_model(weights: str) -> YOLO:
    if weights not in _models:
        _models[weights] = YOLO(weights)
    return _models[weights]


def detect(model: YOLO, image_bgr: np.ndarray, conf=0.25, imgsz=640):
    """Run the model on one BGR image. Returns list of dicts."""
    res = model.predict(image_bgr, conf=conf, imgsz=imgsz, verbose=False)[0]
    names = res.names
    out = []
    for box, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                         res.boxes.cls.cpu().numpy().astype(int)):
        x1, y1, x2, y2 = box.tolist()
        out.append({"class": names[k], "conf": float(c), "box": [x1, y1, x2, y2]})
    return out


def summarize(dets, image_shape):
    """Counts per class + a simple 0-100 pavement condition score (100 = perfect road)."""
    h, w = image_shape[:2]
    counts = Counter(d["class"] for d in dets)
    damage = 0.0
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        area_frac = max(0, (x2 - x1) * (y2 - y1)) / (w * h)
        damage += SEVERITY_WEIGHT.get(d["class"], 1.0) * (0.5 + 10 * area_frac)
    score = max(0.0, 100.0 - 8.0 * damage)
    if score >= 85:
        rating = "Good"
    elif score >= 60:
        rating = "Fair"
    elif score >= 35:
        rating = "Poor"
    else:
        rating = "Very poor"
    return {"counts": dict(counts), "condition_score": round(score, 1), "rating": rating}


def draw(image_bgr: np.ndarray, dets) -> np.ndarray:
    img = image_bgr.copy()
    t = max(2, round(sum(img.shape[:2]) / 600))
    for d in dets:
        x1, y1, x2, y2 = map(int, d["box"])
        color = COLORS.get(d["class"], (0, 255, 0))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, t)
        label = f'{d["class"].replace("_", " ")} {d["conf"]:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, max(th, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img
