"""Motor ONNX Runtime: mismo modelo exportado a ONNX, sin PyTorch (poca RAM)."""
import json
import threading
from typing import Dict, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .imgutils import letterbox, to_input

MAX_DET = 300


class Engine:
    kind = "onnx"
    methods = ["eigencam", "occlusion"]

    def __init__(self, path, imgsz: int, iou: float):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.names: Dict[int, str] = {int(k): v for k, v in json.load(open(path.with_suffix(".names.json"))).items()}
        self.imgsz, self.iou = imgsz or 640, iou
        self.lock = threading.Lock()

    def forward(self, img: np.ndarray):
        lb, r, left, top, nw, nh = letterbox(img, self.imgsz)
        with self.lock:
            pred, p3, p4, p5 = self.sess.run(None, {"images": to_input(lb)})
        return pred[0], {16: p3[0], 19: p4[0], 22: p5[0]}, (r, left, top, nw, nh)

    def predict(self, img: np.ndarray, conf: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Devuelve (xyxy en píxeles de la imagen original, clase, confianza)."""
        pred, _, (r, left, top, _, _) = self.forward(img)
        boxes, scores = pred[:4].T, pred[4:].T          # (N,4) xywh, (N,nc)
        cls = scores.argmax(1)
        best = scores[np.arange(len(cls)), cls]
        keep = best > conf
        boxes, cls, best = boxes[keep], cls[keep], best[keep]
        if not len(best):
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0)
        xywh_tl = np.column_stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2], boxes[:, 3]])
        idx = cv2.dnn.NMSBoxesBatched(xywh_tl.tolist(), best.tolist(), cls.tolist(), conf, self.iou, top_k=MAX_DET)
        idx = np.array(idx).reshape(-1)[:MAX_DET]
        b = xywh_tl[idx]
        xyxy = np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]])
        xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - left) / r     # deshacer el letterbox
        xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - top) / r
        h, w = img.shape[:2]
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        return xyxy, cls[idx], best[idx]

    def features(self, img: np.ndarray):
        _, feats, geom = self.forward(img)
        return feats, geom
