"""Exporta best.pt a ONNX para el despliegue liviano (sin PyTorch en el servidor).

Además de las predicciones, el ONNX devuelve los mapas de características de las
capas 16, 19 y 22 (las que alimentan al cabezal Detect), que usa EigenCAM.

Uso (desde la raíz del repo):
    python deploy/export_onnx.py
Genera api/weights/best.onnx y api/weights/best.names.json
"""
import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
NECK = [16, 19, 22]


class WithFeatures(torch.nn.Module):
    """Recorre la red igual que Ultralytics y devuelve también las capas del cuello."""

    def __init__(self, det):
        super().__init__()
        self.det = det

    def forward(self, x):
        y = []
        for m in self.det.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x)
        pred = x[0] if isinstance(x, (list, tuple)) else x
        return (pred, *[y[i] for i in NECK])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", default=str(ROOT / "api" / "weights" / "best.pt"))
    ap.add_argument("--out", default=str(ROOT / "api" / "weights" / "best.onnx"))
    ap.add_argument("--imgsz", type=int, default=None, help="por defecto, el imgsz con el que se entrenó")
    a = ap.parse_args()
    PT, OUT = Path(a.pt), Path(a.out)
    yolo = YOLO(str(PT))
    IMGSZ = a.imgsz or int(yolo.ckpt.get("train_args", {}).get("imgsz", 640))
    det = yolo.model.float().eval()
    for p in det.parameters():
        p.requires_grad_(False)
    # mismo modo de exportación que Ultralytics: el cabezal devuelve cajas ya decodificadas
    head = det.model[-1]
    head.export = True
    head.format = "onnx"
    head.dynamic = True  # recalcula los anchors según el tamaño de entrada
    wrapper = WithFeatures(det).eval()
    dummy = torch.zeros(1, 3, IMGSZ, IMGSZ)
    with torch.no_grad():
        outs = wrapper(dummy)
    print("salidas:", [tuple(o.shape) for o in outs])
    torch.onnx.export(
        wrapper, dummy, str(OUT), opset_version=17, dynamo=False,
        input_names=["images"], output_names=["pred", "p3", "p4", "p5"],
        # tamaño de entrada variable (múltiplos de 32), igual que Ultralytics en inferencia
        dynamic_axes={"images": {2: "h", 3: "w"}, "pred": {2: "anchors"},
                      "p3": {2: "h3", 3: "w3"}, "p4": {2: "h4", 3: "w4"}, "p5": {2: "h5", 3: "w5"}},
    )
    json.dump({int(k): v for k, v in yolo.names.items()}, open(OUT.with_suffix(".names.json"), "w"), indent=1)
    json.dump({"imgsz": IMGSZ, "source": PT.name}, open(OUT.with_suffix(".meta.json"), "w"), indent=1)
    print(f"ONNX: {OUT} ({OUT.stat().st_size / 1e6:.1f} MB) · imgsz {IMGSZ}")


if __name__ == "__main__":
    main()
