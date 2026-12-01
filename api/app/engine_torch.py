"""Motor PyTorch + Ultralytics (permite Grad-CAM, que necesita gradientes)."""
import threading
from typing import Dict, Tuple

import numpy as np
import torch
from ultralytics import YOLO

from .imgutils import letterbox, to_input

NECK = [16, 19, 22]


class Engine:
    kind = "torch"
    methods = ["gradcam", "eigencam", "occlusion"]

    def __init__(self, path, imgsz: int, iou: float):
        self.model = YOLO(str(path))
        self.names: Dict[int, str] = self.model.names
        self.imgsz = imgsz or int(self.model.ckpt.get("train_args", {}).get("imgsz", 640))
        self.iou = iou
        self.lock = threading.Lock()  # el predictor de Ultralytics no es thread-safe

    @property
    def net(self):
        return self.model.model  # DetectionModel de PyTorch

    def predict(self, img: np.ndarray, conf: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with self.lock:
            r = self.model.predict(img, conf=conf, iou=self.iou, imgsz=self.imgsz, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def features(self, img: np.ndarray):
        lb, r, left, top, nw, nh = letterbox(img, self.imgsz)
        acts = {}
        hooks = [self.net.model[i].register_forward_hook(lambda m, i_, o, k=i: acts.__setitem__(k, o.detach()[0].numpy()))
                 for i in NECK]
        try:
            with self.lock, torch.no_grad():
                self.net(torch.from_numpy(to_input(lb)))
        finally:
            for h in hooks:
                h.remove()
        return acts, (r, left, top, nw, nh)
