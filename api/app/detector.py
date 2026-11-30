"""Carga del modelo (PyTorch u ONNX, según BACKEND) y análisis de un fotograma."""
import json
import time
from typing import Dict, Optional

import cv2
import numpy as np

from .compliance import evaluate
from .config import BACKEND, CONF, IMGSZ, IOU, MODEL_PATH, THRESHOLDS_PATH
from .labels import ES, group_of

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo en {MODEL_PATH}. Copia tu best.pt en api/weights/ "
        "(o genera best.onnx con deploy/export_onnx.py) o define MODEL_PATH."
    )

if BACKEND == "onnx":
    from .engine_onnx import Engine
else:
    from .engine_torch import Engine

engine = Engine(MODEL_PATH, IMGSZ, IOU)
NAMES: Dict[int, str] = engine.names

# Umbral por clase (modo "auto"); si no existe el archivo, se usa CONF para todas
CLASS_CONF: Dict[str, float] = json.load(open(THRESHOLDS_PATH)) if THRESHOLDS_PATH.exists() else {}


def bytes_to_image(buf: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("El archivo no es una imagen válida.")
    return img


def predict(img: np.ndarray, conf: Optional[float] = None):
    """(xyxy, clase, confianza) como arrays de numpy."""
    return engine.predict(img, conf or CONF)


def analyse(img: np.ndarray, conf: Optional[float] = None) -> Dict:
    """conf=None -> umbral automático por clase; conf=x -> el mismo umbral x para todas."""
    auto = conf is None and bool(CLASS_CONF)
    t0 = time.perf_counter()
    xyxy, cls, cf = predict(img, min(CLASS_CONF.values()) if auto else conf)
    ms = (time.perf_counter() - t0) * 1000

    boxes = []
    for b, c, s in zip(xyxy, cls, cf):
        name = NAMES[int(c)]
        if auto and s < CLASS_CONF.get(name, CONF):
            continue
        boxes.append({
            "cls": name,
            "cls_es": ES.get(name, name),
            "group": group_of(name),
            "conf": round(float(s), 4),
            "xyxy": [round(float(v), 1) for v in b],
        })

    out = evaluate(boxes)
    out.update({
        "boxes": boxes,
        "image_size": {"w": int(img.shape[1]), "h": int(img.shape[0])},
        "inference_ms": round(ms, 1),
        "conf_threshold": "auto" if auto else (conf or CONF),
    })
    return out
