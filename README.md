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

## Despliegue (Hugging Face Spaces)
La API usa ~1 GB de RAM (PyTorch + YOLO11n + Grad-CAM), por eso se despliega en un Space
Docker gratuito (16 GB) en lugar del plan gratis de Render (512 MB).
```bash
pip install huggingface_hub
export HF_TOKEN=hf_xxx   # token de escritura
python deploy/hf_deploy.py
```
