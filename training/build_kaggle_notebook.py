"""Genera training/04_entrenamiento_v2_kaggle.ipynb (incluye merge_datasets.py dentro)."""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
merge_src = (HERE / "merge_datasets.py").read_text()
nb = nbf.v4.new_notebook()
C = []
C.append(nbf.v4.new_markdown_cell("""# Entrenamiento v2 — modelo confiable de detección de EPP
**Grupo 1 · Machine Learning UPAO 2026-20**

Datos: Construction-PPE **v1** (nuestro dataset original) + **v2** (Ultralytics, nov. 2026), unificados a 11 clases.
El **test original de v1 queda intacto** para comparar con el modelo base (mAP50 test = 0.528), y se aparta un **test_v2** de 150 imágenes de obra.

Experimentos (se cambia una cosa a la vez):

| Exp | Modelo | imgsz | Mide |
|---|---|---|---|
| E1 | YOLO11n | 640 | efecto de más datos |
| E2 | YOLO11s | 640 | + modelo más grande |
| E3 | YOLO11s | 960 | + más resolución |
| E4 | YOLO11m | 960 | el más potente |

**Cómo correrlo en Kaggle:** Accelerator **GPU T4** e Internet **On** (no hace falta agregar inputs: los datos se descargan solos).
Luego **Save Version → Save & Run All (Commit)**: corre en segundo plano (máx. 12 h) y los resultados quedan en la pestaña **Output** de la versión.
- `RUN = "A"`: E1, E2, E3 (~5 h) · `RUN = "B"`: E4 (~6 h) · `RUN = "C"`: E3 + E4 (~8-9 h)

⚠️ Usar **Save Version → Save & Run All (Commit)**. Si se ejecuta con "Run All" en una sesión interactiva,
al apagarse la sesión se borra `/kaggle/working` y se pierden los pesos."""))
C.append(nbf.v4.new_code_cell('''RUN = "E3"  # "E3" = solo el ganador (~3 h) | "A" = E1-E3 | "B" = E4 | "C" = E3 + E4 | "ALL" = todos

EXPERIMENTS = {
    "E1_yolo11n_640": dict(model="yolo11n.pt", imgsz=640, batch=32),
    "E2_yolo11s_640": dict(model="yolo11s.pt", imgsz=640, batch=32),
    "E3_yolo11s_960": dict(model="yolo11s.pt", imgsz=960, batch=16),
    "E4_yolo11m_960": dict(model="yolo11m.pt", imgsz=960, batch=8),
}
GROUPS = {"A": ["E1_yolo11n_640", "E2_yolo11s_640", "E3_yolo11s_960"], "B": ["E4_yolo11m_960"],
          "C": ["E3_yolo11s_960", "E4_yolo11m_960"], "E3": ["E3_yolo11s_960"]}
SELECTED = list(EXPERIMENTS) if RUN == "ALL" else GROUPS[RUN]

# Hiperparámetros comunes (iguales para todos los experimentos)
COMMON = dict(epochs=150, patience=30, optimizer="auto", cos_lr=True, close_mosaic=15,
              seed=0, deterministic=True, cache=True, workers=4, plots=True, exist_ok=True)
TIME_BUDGET_H = 11.0   # no empezar un experimento si ya pasó este tiempo (Kaggle corta a las 12 h)
print("Se correrán:", SELECTED)'''))
C.append(nbf.v4.new_code_cell('''!pip install -q ultralytics
import torch, time, json, glob, os, shutil, subprocess
from pathlib import Path
print("GPU:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
T0 = time.time()
W = Path("/kaggle/working"); OUT = W / "outputs"; OUT.mkdir(exist_ok=True)'''))
C.append(nbf.v4.new_markdown_cell("## 1. Datos: v1 (input de Kaggle) + v2 (descarga) → dataset unificado"))
C.append(nbf.v4.new_code_cell("%%writefile /kaggle/working/merge_datasets.py\n" + merge_src))
C.append(nbf.v4.new_code_cell('''# v1: nuestro dataset original (Ultralytics lo reemplazó en nov. 2026; se conserva en la rama dataset-v1 del repo)
BASE = "https://github.com/Angel14Salva/epp-detector-upao/raw/dataset-v1"
EXPECTED_SHA = "fd199d1b66826d5aeba333e38e9430eabd194acc4f62e7258f04457b3d67b66c"
cmd = f"mkdir -p {W}/v1 && cd {W}/v1 && " + " && ".join(
    f"curl -sSL -o p{i} {BASE}/construction-ppe-original.zip.part{i}" for i in range(4)) + " && cat p0 p1 p2 p3 > ds.zip && rm p0 p1 p2 p3"
subprocess.run(cmd, shell=True, check=True)
sha = subprocess.run(f"sha256sum {W}/v1/ds.zip", shell=True, capture_output=True, text=True).stdout.split()[0]
assert sha == EXPECTED_SHA, f"El zip de v1 no coincide (sha256 {sha})"
subprocess.run(f"cd {W}/v1 && unzip -q -o ds.zip && rm ds.zip", shell=True, check=True)
print("v1 OK (sha256 verificado)")

# v2: Construction-PPE de Ultralytics (nov. 2026, CC BY 4.0)
subprocess.run(f"mkdir -p {W}/v2 && cd {W}/v2 && curl -sSL -o v2.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip && unzip -q -o v2.zip && rm v2.zip", shell=True, check=True)

!python /kaggle/working/merge_datasets.py --v1 /kaggle/working/v1/construction-ppe --v2 /kaggle/working/v2/construction-ppe --out /kaggle/working/merged
DATA = str(W / "merged" / "data.yaml"); DATA_V2 = str(W / "merged" / "data_test_v2.yaml")'''))
C.append(nbf.v4.new_markdown_cell("## 2. Entrenamiento y evaluación de cada experimento"))
C.append(nbf.v4.new_code_cell('''from ultralytics import YOLO

def metrics(r):
    names = r.names
    return {
        "map50": float(r.box.map50), "map50_95": float(r.box.map), "precision": float(r.box.mp), "recall": float(r.box.mr),
        "per_class": {names[int(c)]: {"ap50": float(r.box.ap50[i]), "ap50_95": float(r.box.ap[i]),
                                      "p": float(r.box.p[i]), "r": float(r.box.r[i])}
                      for i, c in enumerate(r.box.ap_class_index)},
        "speed_ms": r.speed,
    }

SUMMARY = {}
for name in SELECTED:
    if (time.time() - T0) / 3600 > TIME_BUDGET_H:
        print(f"⏭  {name}: sin tiempo, se salta"); continue
    cfg = EXPERIMENTS[name]; t = time.time()
    print(f"\\n{'='*70}\\n▶ {name}  {cfg}\\n{'='*70}")
    try:
        model = YOLO(cfg["model"])
        model.train(data=DATA, imgsz=cfg["imgsz"], batch=cfg["batch"], device=0,
                    project=str(W / "runs"), name=name, **COMMON)
        run_dir = W / "runs" / name
        best = YOLO(str(run_dir / "weights" / "best.pt"))
        res = {"config": cfg, "train_hours": round((time.time() - t) / 3600, 2)}
        for split, data in [("val", DATA), ("test_v1", DATA), ("test_v2", DATA_V2)]:
            r = best.val(data=data, split="val" if split == "val" else "test", imgsz=cfg["imgsz"], batch=16,
                         device=0, plots=True, project=str(W / "runs"), name=f"{name}_{split}", exist_ok=True)
            res[split] = metrics(r)
        # guardar todo lo útil para el informe
        dst = OUT / name; dst.mkdir(exist_ok=True)
        shutil.copy(run_dir / "weights" / "best.pt", dst / "best.pt")
        for f in ["results.csv", "results.png", "args.yaml", "labels.jpg"]:
            if (run_dir / f).exists(): shutil.copy(run_dir / f, dst / f)
        for split in ["val", "test_v1", "test_v2"]:
            for f in glob.glob(str(W / "runs" / f"{name}_{split}" / "*.png")):
                shutil.copy(f, dst / f"{split}_{Path(f).name}")
        json.dump(res, open(dst / "metrics.json", "w"), indent=1)
        SUMMARY[name] = res
        print(f"✔ {name}: val mAP50={res['val']['map50']:.3f} | test_v1={res['test_v1']['map50']:.3f} | test_v2={res['test_v2']['map50']:.3f} | {res['train_hours']} h")
    except Exception as e:
        print(f"✗ {name} falló: {e}")
    finally:
        torch.cuda.empty_cache()
json.dump(SUMMARY, open(OUT / f"summary_{RUN}.json", "w"), indent=1)'''))
C.append(nbf.v4.new_markdown_cell("## 3. Resumen y descarga"))
C.append(nbf.v4.new_code_cell('''print(f"{'Experimento':<18}{'val':>8}{'test_v1':>9}{'test_v2':>9}{'horas':>7}")
for n, r in SUMMARY.items():
    print(f"{n:<18}{r['val']['map50']:>8.3f}{r['test_v1']['map50']:>9.3f}{r['test_v2']['map50']:>9.3f}{r['train_hours']:>7}")
print("\\nReferencia (modelo base, solo v1, YOLO11n 640): test_v1 mAP50 = 0.528")

shutil.make_archive(str(W / f"resultados_{RUN}"), "zip", OUT)
from IPython.display import FileLink
FileLink(f"resultados_{RUN}.zip")'''))
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
nbf.write(nb, HERE / "04_entrenamiento_v2_kaggle.ipynb")
print("ok")
