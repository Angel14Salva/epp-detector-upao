"""Configuración central de la API (se puede sobreescribir con variables de entorno)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Motor de inferencia:
#   torch -> PyTorch + Ultralytics (~1 GB de RAM). Explicabilidad: Grad-CAM, EigenCAM y oclusión.
#   onnx  -> ONNX Runtime (~200 MB de RAM), para el despliegue gratuito. EigenCAM y oclusión.
BACKEND = os.getenv("BACKEND", "torch").lower()
_DEFAULT_MODEL = "best.onnx" if BACKEND == "onnx" else "best.pt"
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "weights" / _DEFAULT_MODEL))

# Tamaño de entrada: el de la variable IMGSZ, o el guardado junto al modelo (best.meta.json),
# o el del entrenamiento (motor PyTorch). Si no hay ninguno, 640.
_META = MODEL_PATH.with_suffix(".meta.json")
IMGSZ = int(os.getenv("IMGSZ")) if os.getenv("IMGSZ") else (
    int(__import__("json").load(open(_META)).get("imgsz", 640)) if _META.exists() else None)

# Umbral global (sección 6 del informe). Solo se usa si no hay umbrales por clase.
CONF = float(os.getenv("CONF", "0.5"))
IOU = float(os.getenv("IOU", "0.45"))


# EPP mínimo exigido para declarar que una persona "cumple".
# El resto (guantes, botas, lentes) se reporta, pero solo cuenta si se detecta su ausencia.
REQUIRED_EPP = [s.strip() for s in os.getenv("REQUIRED_EPP", "helmet,vest").split(",") if s.strip()]

# Video: analizar 1 de cada N fotogramas, hasta un máximo
VIDEO_STRIDE = int(os.getenv("VIDEO_STRIDE", "5"))
VIDEO_MAX_SAMPLES = int(os.getenv("VIDEO_MAX_SAMPLES", "120"))

# Orígenes permitidos para CORS (separados por coma). "*" para desarrollo.
CORS_ORIGINS = [s.strip() for s in os.getenv("CORS_ORIGINS", "*").split(",")]

# Umbrales por clase calibrados en VALIDACIÓN (máximo F1); ver benchmark/tune_thresholds.py.
# Si el archivo existe, son el modo por defecto ("auto"); un conf explícito en la petición los reemplaza.
THRESHOLDS_PATH = MODEL_PATH.with_suffix(".thresholds.json")

# Oclusión: tamaño de la cuadrícula (grid x grid inferencias). En el servidor gratuito conviene 6.
OCCLUSION_GRID = int(os.getenv("OCCLUSION_GRID", "8"))
