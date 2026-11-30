"""Explicabilidad del detector (sección 8 del informe).

Dos técnicas complementarias, ambas sobre UNA detección concreta:

1. Grad-CAM: retropropaga el puntaje de la clase de esa caja hasta las capas
   del cuello de la red (P3, P4, P5) y muestra qué zonas de la imagen
   activaron la predicción. Es la técnica "de caja blanca": mira por dentro.

2. Sensibilidad por oclusión: tapa la imagen por partes con un parche gris
   y mide cuánto cae la confianza de esa misma detección. Es la técnica
   "de caja negra", de la misma familia que LIME: no mira los pesos, solo
   perturba la entrada y observa la salida.

Si ambos mapas coinciden sobre el objeto (el casco, el chaleco...), el modelo
está mirando lo correcto. Si se van al fondo, hay un atajo o sesgo.
"""
import base64
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

from . import detector
from .config import IMGSZ

NECK_LAYERS = [16, 19, 22]  # entradas del cabezal Detect: strides 8, 16, 32


# ── utilidades ────────────────────────────────────────────────────────────
def _letterbox(img: np.ndarray, size: int = IMGSZ):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    out = cv2.copyMakeBorder(resized, top, size - nh - top, left, size - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, left, top, nw, nh


def _to_tensor(img_lb: np.ndarray) -> torch.Tensor:
    x = img_lb[:, :, ::-1].transpose(2, 0, 1).copy()  # BGR->RGB, HWC->CHW
    return torch.from_numpy(x).float().unsqueeze(0) / 255.0


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _overlay(img: np.ndarray, heat: np.ndarray, box: Optional[List[float]] = None) -> str:
    heat = np.clip(heat, 0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(img, 0.55, color, 0.45, 0)
    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 2)
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(enc).decode()


def _pick_target(analysis: Dict, cls: Optional[str], xyxy: Optional[List[float]]) -> Optional[Dict]:
    boxes = [b for b in analysis["boxes"] if b["cls"] != "Person"] or analysis["boxes"]
    if not boxes:
        return None
    if xyxy is not None:
        cands = [b for b in boxes if cls is None or b["cls"] == cls]
        return max(cands or boxes, key=lambda b: _iou(b["xyxy"], xyxy))
    # por defecto: la ausencia de EPP más segura; si no hay, la detección más segura
    missing = [b for b in boxes if b["group"] == "missing"]
    return max(missing or boxes, key=lambda b: b["conf"])


def _net():
    return detector.model.model  # DetectionModel de PyTorch


# ── Grad-CAM ──────────────────────────────────────────────────────────────
def gradcam(img: np.ndarray, target: Dict) -> np.ndarray:
    lb, r, left, top, nw, nh = _letterbox(img)
    x = _to_tensor(lb)
    net = _net()
    cls_id = {v: k for k, v in detector.NAMES.items()}[target["cls"]]
    # caja objetivo en coordenadas de la imagen con letterbox (640x640)
    tb = [target["xyxy"][0] * r + left, target["xyxy"][1] * r + top,
          target["xyxy"][2] * r + left, target["xyxy"][3] * r + top]

    acts: Dict[int, torch.Tensor] = {}
    hooks = [net.model[i].register_forward_hook(lambda m, i_, o, k=i: acts.__setitem__(k, o))
             for i in NECK_LAYERS]
    try:
        with detector._lock, torch.enable_grad():
            x.requires_grad_(True)
            out = net(x)
            pred = out[0] if isinstance(out, (list, tuple)) else out  # (1, 4+nc, N)
            pred = pred[0]
            xywh, scores = pred[:4], pred[4:]
            boxes = torch.stack([xywh[0] - xywh[2] / 2, xywh[1] - xywh[3] / 2,
                                 xywh[0] + xywh[2] / 2, xywh[1] + xywh[3] / 2], 0).T
            tb_t = torch.tensor(tb, dtype=boxes.dtype)
            ix1 = torch.maximum(boxes[:, 0], tb_t[0]); iy1 = torch.maximum(boxes[:, 1], tb_t[1])
            ix2 = torch.minimum(boxes[:, 2], tb_t[2]); iy2 = torch.minimum(boxes[:, 3], tb_t[3])
            inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
            area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            iou = inter / (area + (tb[2] - tb[0]) * (tb[3] - tb[1]) - inter + 1e-9)
            s = scores[cls_id].detach() * (iou.detach() > 0.5)
            anchor = int(torch.argmax(s)) if s.max() > 0 else int(torch.argmax(scores[cls_id].detach() * iou.detach()))
            net.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(scores[cls_id, anchor], [acts[i] for i in NECK_LAYERS], allow_unused=True)
    finally:
        for h in hooks:
            h.remove()

    # la detección sale de UNA escala (P3, P4 o P5): se usa solo esa capa
    sizes = [acts[i].shape[2] * acts[i].shape[3] for i in NECK_LAYERS]
    level = 0
    while level < len(sizes) - 1 and anchor >= sum(sizes[:level + 1]):
        level += 1
    a, g = acts[NECK_LAYERS[level]].detach()[0], grads[level]
    cam = np.zeros((IMGSZ, IMGSZ), np.float32)
    if g is not None:
        w = g[0].mean(dim=(1, 2))                     # peso de cada canal
        c = torch.relu((w[:, None, None] * a).sum(0)).numpy()
        if c.max() > 0:
            cam = cv2.resize(c / c.max(), (IMGSZ, IMGSZ), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0, 1)
    cam = cam[top:top + nh, left:left + nw]           # quitar el relleno
    return cv2.resize(cam, (img.shape[1], img.shape[0]))


# ── Sensibilidad por oclusión ─────────────────────────────────────────────
def occlusion(img: np.ndarray, target: Dict, grid: int = 8) -> np.ndarray:
    h, w = img.shape[:2]
    base = target["conf"]
    heat = np.zeros((grid, grid), np.float32)
    ph, pw = h / grid, w / grid
    for gy in range(grid):
        for gx in range(grid):
            occ = img.copy()
            y1, y2, x1, x2 = int(gy * ph), int((gy + 1) * ph), int(gx * pw), int((gx + 1) * pw)
            occ[y1:y2, x1:x2] = 114
            res = detector.predict(occ, conf=0.05)
            best = 0.0
            for bx, c, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                if detector.NAMES[int(c)] == target["cls"] and _iou(bx.tolist(), target["xyxy"]) > 0.3:
                    best = max(best, float(cf))
            heat[gy, gx] = max(0.0, base - best)      # cuánto cae la confianza
    if heat.max() > 0:
        heat /= heat.max()
    return cv2.resize(heat, (w, h), interpolation=cv2.INTER_CUBIC)


def _focus_metrics(heat: np.ndarray, box: List[float]) -> Dict:
    """Dos medidas estándar para comparar un mapa de calor con la caja detectada.

    - pointing_hit: el píxel más caliente del mapa cae dentro de la caja ("pointing game").
    - concentration: atención media dentro de la caja / atención media en toda la imagen.
      1.0 = igual que el fondo; 5.0 = cinco veces más atención sobre el objeto.
    """
    h, w = heat.shape
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    py, px = np.unravel_index(int(np.argmax(heat)), heat.shape)
    inside = heat[y1:y2, x1:x2]
    mean_all = float(heat.mean())
    conc = float(inside.mean()) / mean_all if mean_all > 0 and inside.size else 0.0
    return {
        "pointing_hit": bool(x1 <= px < x2 and y1 <= py < y2),
        "concentration": round(conc, 2),
    }


def explain(img: np.ndarray, method: str = "gradcam", cls: Optional[str] = None,
            xyxy: Optional[List[float]] = None, grid: int = 8) -> Dict:
    analysis = detector.analyse(img, conf=0.25)
    target = _pick_target(analysis, cls, xyxy)
    if target is None:
        return {"error": "No hay detecciones que explicar en esta imagen."}
    heat = gradcam(img, target) if method == "gradcam" else occlusion(img, target, grid)
    heat = np.where(heat < 0.15, 0, heat)  # se descarta el ruido muy tenue del fondo
    return {
        "method": method,
        "target": target,
        **_focus_metrics(heat, target["xyxy"]),
        "overlay_b64": _overlay(img, heat, target["xyxy"]),
        "candidates": [b for b in analysis["boxes"] if b["cls"] != "Person"],
    }
