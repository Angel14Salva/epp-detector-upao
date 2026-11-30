"""Carga del modelo YOLO11n y función de análisis de un fotograma."""
import threading
import time
from typing import Dict, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from .compliance import evaluate
from .config import CONF, IMGSZ, IOU, MODEL_PATH
from .labels import ES, group_of

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo en {MODEL_PATH}. Copia tu best.pt en api/weights/ "
        "o define la variable de entorno MODEL_PATH."
    )

model = YOLO(str(MODEL_PATH))
NAMES: Dict[int, str] = model.names
_lock = threading.Lock()  # el predictor de Ultralytics no es thread-safe


def bytes_to_image(buf: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("El archivo no es una imagen válida.")
    return img


def predict(img: np.ndarray, conf: Optional[float] = None):
    with _lock:
        return model.predict(img, conf=conf or CONF, iou=IOU, imgsz=IMGSZ, verbose=False)[0]


def analyse(img: np.ndarray, conf: Optional[float] = None) -> Dict:
    t0 = time.perf_counter()
    res = predict(img, conf)
    ms = (time.perf_counter() - t0) * 1000

    boxes = []
    for xyxy, c, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
        cls = NAMES[int(c)]
        boxes.append({
            "cls": cls,
            "cls_es": ES.get(cls, cls),
            "group": group_of(cls),
            "conf": round(float(cf), 4),
            "xyxy": [round(float(v), 1) for v in xyxy],
        })

    out = evaluate(boxes)
    out.update({
        "boxes": boxes,
        "image_size": {"w": int(img.shape[1]), "h": int(img.shape[0])},
        "inference_ms": round(ms, 1),
        "conf_threshold": conf or CONF,
    })
    return out
