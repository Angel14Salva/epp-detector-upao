"""Utilidades de imagen compartidas por los motores y la explicabilidad."""
import cv2
import numpy as np


def letterbox(img: np.ndarray, size: int, stride: int = 32):
    """Redimensiona manteniendo la proporción (lado mayor = size) y rellena con gris (114)
    solo hasta el múltiplo de 32 más cercano, igual que Ultralytics en inferencia
    (p. ej. 640x480 en vez de 640x640). Devuelve la imagen y los parámetros para deshacerlo."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = ((size - nw) % stride) / 2, ((size - nh) % stride) / 2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, left, top, nw, nh


def to_input(img_lb: np.ndarray) -> np.ndarray:
    """BGR HWC uint8 -> RGB NCHW float32 en [0, 1]."""
    x = img_lb[:, :, ::-1].transpose(2, 0, 1)
    return np.ascontiguousarray(x, dtype=np.float32)[None] / 255.0
