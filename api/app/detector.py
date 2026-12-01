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


ZOOM_OUT = (2, 3)  # factores de "alejamiento" para fotos de cerca


def _nms_merge(xyxy, cls, cf, iou_thr=0.5):
    """NMS por clase sobre detecciones de varias escalas: se queda con la más segura."""
    if not len(cf):
        return xyxy, cls, cf
    keep = []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        b = xyxy[idx]
        k = cv2.dnn.NMSBoxes([[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in b.tolist()],
                             cf[idx].tolist(), 0.0, iou_thr)
        keep.extend(idx[np.array(k).reshape(-1)])
    keep = np.array(sorted(keep, key=lambda i: -cf[i]), dtype=int)
    return xyxy[keep], cls[keep], cf[keep]


def predict_multiscale(img: np.ndarray, conf: Optional[float] = None):
    """Para fotos de cerca: además de la imagen original, la analiza "alejada" (centrada en un
    lienzo gris 2x y 3x más grande, así los objetos se ven del tamaño que el modelo vio al
    entrenar) y une los resultados con NMS por clase."""
    h, w = img.shape[:2]
    outs = [engine.predict(img, conf or CONF)]
    for f in ZOOM_OUT:
        # "alejar" = achicar la foto f veces y centrarla en un lienzo gris del MISMO tamaño
        # (equivale a un lienzo f veces más grande, sin el costo de memoria ni de tiempo)
        sw, sh = max(1, round(w / f)), max(1, round(h / f))
        canvas = np.full((h, w, 3), 114, np.uint8)
        top, left = (h - sh) // 2, (w - sw) // 2
        canvas[top:top + sh, left:left + sw] = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        xyxy, cls, cf = engine.predict(canvas, conf or CONF)
        if len(cf):
            xyxy = (xyxy - np.array([left, top, left, top], dtype=xyxy.dtype)) * np.array([w / sw, h / sh, w / sw, h / sh], dtype=xyxy.dtype)
            xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
            xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        outs.append((xyxy, cls, cf))
    xyxy = np.concatenate([o[0].reshape(-1, 4) for o in outs]).astype(np.float32)
    cls = np.concatenate([o[1] for o in outs]).astype(int)
    cf = np.concatenate([o[2] for o in outs]).astype(np.float32)
    xyxy, cls, cf = _nms_merge(xyxy, cls, cf)
    # un mismo objeto visto a distintas escalas puede quedar con cajas de distinto tamaño:
    # si una caja está casi entera dentro de otra MÁS SEGURA de la misma clase, es un duplicado
    keep = np.ones(len(cf), bool)
    order = np.argsort(-cf)
    for a_i, a in enumerate(order):
        if not keep[a]:
            continue
        for b in order[a_i + 1:]:
            if not keep[b] or cls[b] != cls[a]:
                continue
            ax, bx = xyxy[a], xyxy[b]
            inter = max(0, min(ax[2], bx[2]) - max(ax[0], bx[0])) * max(0, min(ax[3], bx[3]) - max(ax[1], bx[1]))
            if inter / max((bx[2] - bx[0]) * (bx[3] - bx[1]), 1e-6) > 0.8:
                keep[b] = False
    xyxy, cls, cf = xyxy[keep], cls[keep], cf[keep]
    return xyxy, cls, cf


def analyse(img: np.ndarray, conf: Optional[float] = None, multiscale: bool = False) -> Dict:
    """conf=None -> umbral automático por clase; conf=x -> el mismo umbral x para todas.
    multiscale=True -> modo "foto de cerca" (3 pasadas: original, alejada x2 y x3)."""
    auto = conf is None and bool(CLASS_CONF)
    t0 = time.perf_counter()
    run = predict_multiscale if multiscale else predict
    xyxy, cls, cf = run(img, min(CLASS_CONF.values()) if auto else conf)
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
    boxes = out.pop("boxes_kept")  # cajas tras las reglas de coherencia
    out.update({
        "boxes": boxes,
        "image_size": {"w": int(img.shape[1]), "h": int(img.shape[0])},
        "inference_ms": round(ms, 1),
        "conf_threshold": "auto" if auto else (conf or CONF),
        "multiscale": multiscale,
    })
    return out
