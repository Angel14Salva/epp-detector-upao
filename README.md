# EPP Detector — Grupo 1 (Machine Learning, UPAO 2026-20)

Detección de equipos de protección personal (EPP) en obra con YOLO11n.

## Estructura
- `api/` — API FastAPI: detección en imagen, video y webcam (WebSocket), cumplimiento por persona y explicabilidad (Grad-CAM y oclusión).
- `notebooks/` — EDA, línea base SVM y entrenamiento del YOLO11n.
- `api/weights/best.pt` — modelo principal (dataset Construction-PPE original, 11 clases).
- `api/weights/best_v2.pt` — modelo reentrenado con la versión 2 del dataset (12 clases).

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
