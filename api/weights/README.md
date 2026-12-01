# Pesos de los modelos

| Archivo | Modelo | Datos | Uso |
|---|---|---|---|
| `best.pt` / `best.onnx` | **YOLO11s, 960 px (E3)** | Construction-PPE v1 + v2 unificado (11 clases) | **Modelo principal de la app** |
| `best.thresholds.json` | umbral por clase (máx. F1 en validación) | | modo "auto" de la API |
| `best.meta.json` / `best.names.json` | tamaño de entrada y nombres de clase | | motor ONNX |
| `base_v1/` | YOLO11n, 640 px (modelo base del informe) | solo v1 (11 clases, `none`) | comparación |
| `otros/solo_dataset_v2.pt` | YOLO11n, 640 px | solo v2 (12 clases) | experimento descartado |

Para volver al modelo base: `MODEL_PATH=api/weights/base_v1/best.onnx` (o `.pt`).
