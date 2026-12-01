# EPP Detector — Grupo 1 (Machine Learning, UPAO 2026-20)

Detección de equipos de protección personal (EPP) en obra con YOLO11n.

## Estructura
- `api/` — API FastAPI: detección en imagen, video y webcam (WebSocket), cumplimiento por persona y explicabilidad (Grad-CAM y oclusión).
- `notebooks/` — EDA, línea base SVM y entrenamiento del YOLO11n.
- `training/` — unión de los datasets v1+v2, notebook de Kaggle (experimentos E1-E4) y evaluación completa.
- `api/weights/` — modelo principal **YOLO11s 960 px (E3)** y el modelo base del informe (ver `api/weights/README.md`).

## Resultados del modelo principal (E3, YOLO11s 960 px, datos v1+v2)
| Conjunto | mAP50 | Cumplimiento por imagen | F1 por persona (incumple) |
|---|---|---|---|
| Validación (v1+v2) | 0.771 | 93.6% | 0.826 |
| Test v1 (141 imgs, mismo test del modelo base: 0.528) | 0.522 | 94.3% | 0.726 |
| Test v2 (150 imgs de obra, nunca vistas) | **0.830** | 88.7% | 0.788 |

Métricas calculadas con `training/evaluate_model.py` (motor ONNX, umbral por clase calibrado en validación).

## Correr la API
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r api/requirements.txt
cd api && uvicorn app.main:app --reload --port 8000
```
Documentación interactiva en `http://localhost:8000/docs`.

## Frontend (React + Vite)
La API sirve el frontend compilado (`web/dist`) en la raíz `/`, así que basta con levantar la API.

Para desarrollar el frontend con recarga en vivo (la API debe estar corriendo en el puerto 8000):
```bash
cd web && npm install && npm run dev   # abre el puerto 5173
```
Después de cambiar el frontend: `npm run build` para regenerar `web/dist`.

## Despliegue (Render, plan gratis)
El servidor usa el **motor ONNX** (`BACKEND=onnx`): el mismo modelo exportado a ONNX, sin PyTorch.
Consume ~200 MB de RAM (PyTorch necesitaba ~1 GB) y da el mismo mAP50 en test (0.530 vs 0.528).
Explicabilidad disponible en el despliegue: oclusión y EigenCAM. Grad-CAM requiere el motor PyTorch (local).

1. En Render: **New → Blueprint** → elegir este repositorio (usa `render.yaml`).
2. Para regenerar el ONNX después de reentrenar: `python deploy/export_onnx.py`.

Correr localmente en modo ONNX: `cd api && BACKEND=onnx uvicorn app.main:app --port 8000`
