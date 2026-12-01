"""Evaluación completa de un modelo sobre el dataset unificado (val, test_v1, test_v2).

1. AP50 por clase (interpolación de 101 puntos, igual que COCO/Ultralytics).
2. Calibración de un umbral de confianza por clase que maximiza el F1 en VALIDACIÓN.
3. Precision/Recall/F1 por clase en cada test, con umbral fijo 0.50 y con el calibrado.
4. Cumplimiento a nivel de IMAGEN (¿hay algún EPP ausente?) y de PERSONA
   (¿esta persona incumple?), usando la misma lógica que la API.

Una sola pasada del modelo por imagen (conf=0.001); los umbrales se aplican después.

Uso (desde la raíz del repo):
    BACKEND=onnx MODEL_PATH=api/weights/best.onnx python training/evaluate_model.py --data datasets/merged \
        --out training/eval_best.json --save-thresholds api/weights/best.thresholds.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
from app import compliance, detector  # noqa: E402
from app.labels import ES, group_of  # noqa: E402

GRID = np.round(np.arange(0.10, 0.71, 0.05), 2)


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ap101(rec, prec):
    if len(rec) == 0 or rec[-1] == 0:
        return 0.0
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([1.0], prec, [0.0])))))
    x = np.linspace(0, 1, 101)
    f = getattr(np, "trapezoid", None) or np.trapz
    return float(f(np.interp(x, mrec, mpre), x))


def load_split(data, split, names):
    items = []
    for img in sorted((data / "images" / split).glob("*")):
        im = cv2.imread(str(img))
        h, w = im.shape[:2]
        lab = data / "labels" / split / f"{img.stem}.txt"
        gts = []
        for r in (open(lab) if lab.exists() else []):
            p = r.split()
            if p:
                x, y, bw, bh = map(float, p[1:5])
                gts.append((names[int(p[0])], [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]))
        t = time.perf_counter()
        xyxy, cls, cf = detector.predict(im, 0.001)
        ms = (time.perf_counter() - t) * 1000
        preds = [(detector.NAMES[int(c)], float(s), [float(v) for v in b]) for b, c, s in zip(xyxy, cls, cf)]
        items.append({"gts": gts, "preds": preds, "ms": ms})
    return items


def match(items, cls, thr):
    """TP/FP/n_gt para una clase con un umbral dado (IoU >= 0.5, cada GT una sola vez)."""
    tp = fp = n = 0
    for it in items:
        g = [b for c, b in it["gts"] if c == cls]
        n += len(g)
        used = set()
        for c, s, b in sorted((p for p in it["preds"] if p[0] == cls and p[1] >= thr), key=lambda p: -p[1]):
            best, jb = 0.0, -1
            for j, gb in enumerate(g):
                if j not in used:
                    o = iou(b, gb)
                    if o > best:
                        best, jb = o, j
            if best >= 0.5:
                used.add(jb); tp += 1
            else:
                fp += 1
    return tp, fp, n


def prf(items, cls, thr):
    tp, fp, n = match(items, cls, thr)
    p = tp / max(tp + fp, 1); r = tp / max(n, 1)
    return {"p": round(p, 4), "r": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4), "n": n}


def ap50(items, cls):
    dets = sorted(((i, s, b) for i, it in enumerate(items) for c, s, b in it["preds"] if c == cls), key=lambda d: -d[1])
    gts = {i: [b for c, b in it["gts"] if c == cls] for i, it in enumerate(items)}
    n = sum(len(v) for v in gts.values())
    if n == 0:
        return None
    used = {i: [False] * len(v) for i, v in gts.items()}
    tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
    for k, (i, _, b) in enumerate(dets):
        best, jb = 0.0, -1
        for j, gb in enumerate(gts[i]):
            o = iou(b, gb)
            if o > best:
                best, jb = o, j
        if best >= 0.5 and not used[i][jb]:
            tp[k] = 1; used[i][jb] = True
        else:
            fp[k] = 1
    ct, cf = np.cumsum(tp), np.cumsum(fp)
    return round(ap101(ct / n, ct / np.maximum(ct + cf, 1e-9)), 4)


def compliance_scores(items, thresholds):
    """Imagen: ¿hay algún EPP ausente? Persona: ¿incumple? (verdad = centro de una caja de
    ausencia anotada dentro de la persona; predicción = lógica de la API)."""
    absence = {c for c in detector.NAMES.values() if group_of(c) == "missing"}
    img_ok = 0; img_pos = 0; y = []; yhat = []
    for it in items:
        boxes = [{"cls": c, "cls_es": ES.get(c, c), "group": group_of(c), "conf": s, "xyxy": b}
                 for c, s, b in it["preds"] if s >= thresholds.get(c, 0.5)]
        res = compliance.evaluate(boxes)
        truth = any(c in absence for c, _ in it["gts"])
        img_pos += truth
        img_ok += (res["verdict"] == "incumple") == truth
        centers = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for c, b in it["gts"] if c in absence]
        for c, pb in it["gts"]:
            if c != "Person":
                continue
            y.append(int(any(pb[0] <= x <= pb[2] and pb[1] <= yy <= pb[3] for x, yy in centers)))
            best = max(res["persons"], key=lambda q: iou(q["xyxy"], pb), default=None)
            yhat.append(int(best is not None and iou(best["xyxy"], pb) >= 0.5 and best["status"] == "incumple"))
    y, yhat = np.array(y), np.array(yhat)
    tp = int(((y == 1) & (yhat == 1)).sum()); fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum()); tn = int(((y == 0) & (yhat == 0)).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {
        "image": {"n": len(items), "with_absence": int(img_pos), "accuracy": round(img_ok / len(items), 4)},
        "person": {"n": int(len(y)), "non_compliant": int(y.sum()), "accuracy": round((tp + tn) / max(len(y), 1), 4),
                   "precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4),
                   "tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--splits", default="val,test_v1,test_v2")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--save-thresholds", type=Path)
    a = ap.parse_args()

    import yaml
    names = yaml.safe_load(open(a.data / "data.yaml"))["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else names
    assert set(names) == set(detector.NAMES.values()), f"Clases distintas: datos {names} / modelo {list(detector.NAMES.values())}"

    splits = a.splits.split(",")
    data = {s: load_split(a.data, s, names) for s in splits}
    out = {"model": str(os.getenv("MODEL_PATH", "")), "backend": detector.engine.kind, "imgsz": detector.engine.imgsz, "splits": {}}

    thresholds = {c: 0.5 for c in names}
    if "val" in data:
        thresholds = {c: float(max(GRID, key=lambda t: prf(data["val"], c, t)["f1"])) for c in names}
        out["thresholds"] = thresholds
        if a.save_thresholds:
            json.dump(thresholds, open(a.save_thresholds, "w"), indent=1)

    for s, items in data.items():
        per = {}
        for c in names:
            ap_c = ap50(items, c)
            if ap_c is None:
                continue
            per[c] = {"ap50": ap_c, "at_0.50": prf(items, c, 0.5), "at_calibrated": prf(items, c, thresholds[c])}
        out["splits"][s] = {
            "n_images": len(items),
            "map50": round(float(np.mean([v["ap50"] for v in per.values()])), 4),
            "f1_mean_at_0.50": round(float(np.mean([v["at_0.50"]["f1"] for v in per.values()])), 4),
            "f1_mean_calibrated": round(float(np.mean([v["at_calibrated"]["f1"] for v in per.values()])), 4),
            "ms_per_image": round(float(np.median([it["ms"] for it in items])), 1),
            "per_class": per,
            "compliance_at_0.50": compliance_scores(items, {c: 0.5 for c in names}),
            "compliance_calibrated": compliance_scores(items, thresholds),
        }
        r = out["splits"][s]
        print(f"{s:<8} mAP50={r['map50']:.3f} | F1 medio @0.50={r['f1_mean_at_0.50']:.3f} -> calibrado={r['f1_mean_calibrated']:.3f}"
              f" | imagen acc={r['compliance_calibrated']['image']['accuracy']:.3f}"
              f" | persona F1={r['compliance_calibrated']['person']['f1']:.3f} | {r['ms_per_image']} ms/img")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
