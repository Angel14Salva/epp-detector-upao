"""Benchmark: nuestro YOLO11n vs. un modelo de EPP público, sobre NUESTRO conjunto de test.

Cada modelo tiene sus propios nombres de clase (p. ej. "Hardhat" vs "helmet"), así que
las predicciones se traducen a nuestras clases y solo se comparan las clases que ambos
modelos conocen. La métrica es AP50 por clase (IoU >= 0.5), calculada igual para todos.

Uso (desde la raíz del repo):
    python benchmark/benchmark.py
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "datasets" / "construction-ppe"
OUT = ROOT / "benchmark" / "results.json"

OURS = ["helmet", "gloves", "vest", "boots", "goggles", "none", "Person",
        "no_helmet", "no_goggle", "no_gloves", "no_boots"]

# Traducción de clases del modelo público a las nuestras
HEXMON_MAP = {
    "Hardhat": "helmet", "Gloves": "gloves", "Safety Vest": "vest", "Goggles": "goggles",
    "Person": "Person", "NO-Hardhat": "no_helmet", "NO-Gloves": "no_gloves",
    "NO-Goggles": "no_goggle",
}

MODELS = [
    {"name": "YOLO11n (nuestro)", "path": str(ROOT / "api" / "weights" / "best.pt"),
     "map": {c: c for c in OURS}},
    {"name": "YOLOv8m Hexmon (público)", "hf": ("Hexmon/vyra-yolo-ppe-detection", "best.pt"),
     "map": HEXMON_MAP},
]


def get_weights(m):
    if "path" in m:
        return m["path"]
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=m["hf"][0], filename=m["hf"][1])


def load_gt(img_path):
    stem = Path(img_path).stem
    lab = DATA / "labels" / "test" / f"{stem}.txt"
    rows = [l.split() for l in open(lab)] if lab.exists() else []
    return [(OURS[int(r[0])], [float(v) for v in r[1:5]]) for r in rows if r]


def xywhn_to_xyxy(b, w, h):
    x, y, bw, bh = b
    return [(x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ap_from_pr(recall, precision):
    """AP con interpolación de 101 puntos (igual que COCO / Ultralytics)."""
    if len(recall) == 0 or recall[-1] == 0:
        return 0.0  # sin predicciones o sin aciertos: AP = 0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x)) if hasattr(np, "trapezoid") \
        else float(np.trapz(np.interp(x, mrec, mpre), x))


def evaluate(model_cfg, images):
    model = YOLO(get_weights(model_cfg))
    names = model.names
    cmap = model_cfg["map"]
    unknown = [k for k in cmap if k not in names.values()]
    if unknown:
        print(f"  ⚠ estas clases del mapeo no existen en el modelo: {unknown}")
    print(f"  clases del modelo: {list(names.values())}")
    classes = sorted(set(cmap.values()))
    preds = {c: [] for c in classes}   # (img, conf, box)
    gts = {c: {} for c in classes}     # img -> [boxes]
    n_gt = {c: 0 for c in classes}
    times = []
    for p in images:
        t0 = time.perf_counter()
        r = model.predict(p, conf=0.001, iou=0.6, imgsz=640, verbose=False, device="cpu")[0]
        times.append((time.perf_counter() - t0) * 1000)
        h, w = r.orig_shape
        for cls, b in load_gt(p):
            if cls in gts:
                gts[cls].setdefault(p, []).append(xywhn_to_xyxy(b, w, h))
                n_gt[cls] += 1
        for bx, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            ours = cmap.get(names[int(c)])
            if ours:
                preds[ours].append((p, float(cf), bx.tolist()))

    per_class = {}
    for c in classes:
        if n_gt[c] == 0:
            continue
        dets = sorted(preds[c], key=lambda d: -d[1])
        used = {k: [False] * len(v) for k, v in gts[c].items()}
        tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
        for i, (img, _, box) in enumerate(dets):
            best, j_best = 0.0, -1
            for j, g in enumerate(gts[c].get(img, [])):
                o = iou(box, g)
                if o > best:
                    best, j_best = o, j
            if best >= 0.5 and not used[img][j_best]:
                tp[i] = 1; used[img][j_best] = True
            else:
                fp[i] = 1
        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        rec = ctp / n_gt[c]
        prec = ctp / np.maximum(ctp + cfp, 1e-9)
        per_class[c] = {"ap50": round(ap_from_pr(rec, prec), 4), "instances": n_gt[c],
                        "predictions": len(dets), "recall_max": round(float(rec[-1]) if len(rec) else 0.0, 3)}

    size_mb = os.path.getsize(get_weights(model_cfg)) / 1e6
    return {
        "classes_model": list(names.values()),
        "per_class": per_class,
        "params_m": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
        "size_mb": round(size_mb, 1),
        "ms_per_image_cpu": round(float(np.median(times[3:] or times)), 1),
    }


def main():
    images = sorted(glob.glob(str(DATA / "images" / "test" / "*")))
    if not images:
        sys.exit(f"No hay imágenes en {DATA}/images/test")
    only = sys.argv[1:]  # opcional: nombres de modelos a correr
    results = {}
    for m in MODELS:
        if only and not any(o.lower() in m["name"].lower() for o in only):
            continue
        print(f"\n▶ {m['name']} ({len(images)} imágenes de test)")
        try:
            results[m["name"]] = evaluate(m, images)
        except Exception as e:  # p. ej. sin acceso a Hugging Face
            print(f"  ✗ no se pudo evaluar: {e}")

    # Comparación justa: solo clases que TODOS los modelos evaluados conocen
    common = set.intersection(*(set(r["per_class"]) for r in results.values())) if results else set()
    print("\n" + "=" * 72)
    print(f"{'Clase':<12}" + "".join(f"{n[:26]:>28}" for n in results))
    for c in sorted(common, key=OURS.index):
        print(f"{c:<12}" + "".join(f"{r['per_class'][c]['ap50']:>28.3f}" for r in results.values()))
    print("-" * 72)
    for n, r in results.items():
        r["map50_common"] = round(float(np.mean([r["per_class"][c]["ap50"] for c in common])), 4) if common else None
    print(f"{'(n.º de predicciones por clase en results.json)':<12}")
    print(f"{'mAP50 común':<12}" + "".join(f"{r['map50_common']:>28.3f}" for r in results.values()))
    print(f"{'Parámetros':<12}" + "".join(f"{str(r['params_m']) + ' M':>28}" for r in results.values()))
    print(f"{'Peso':<12}" + "".join(f"{str(r['size_mb']) + ' MB':>28}" for r in results.values()))
    print(f"{'ms/img CPU':<12}" + "".join(f"{r['ms_per_image_cpu']:>28}" for r in results.values()))
    print(f"\nClases comparadas: {', '.join(sorted(common, key=OURS.index))}")
    json.dump({"common_classes": sorted(common), "models": results}, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"Resultados guardados en {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
