"""API de detección de EPP — Grupo 1, Machine Learning UPAO 2026-20."""
import os
import tempfile
import time
from collections import Counter
from typing import Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import detector
from .config import BACKEND, BASE_DIR, CORS_ORIGINS, MODEL_PATH, OCCLUSION_GRID, VIDEO_MAX_SAMPLES, VIDEO_STRIDE
from .labels import ES
from . import explain as xai

app = FastAPI(
    title="EPP Detector API",
    description="Detección de equipos de protección personal en obra con YOLO11n (Construction-PPE).",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

STARTED = time.time()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_PATH.name,
        "backend": detector.engine.kind,
        "imgsz": detector.engine.imgsz,
        "explain_methods": detector.engine.methods,
        "class_thresholds": detector.CLASS_CONF,
        "classes": list(detector.NAMES.values()),
        "uptime_s": round(time.time() - STARTED),
    }


@app.post("/detect/image")
async def detect_image(
    file: UploadFile = File(...),
    conf: Optional[float] = Query(None, ge=0.05, le=0.95, description="Vacío = umbral automático por clase"),
    multiscale: bool = Query(False, description="Modo 'foto de cerca': analiza también la imagen alejada (3x más lento)"),
):
    try:
        img = detector.bytes_to_image(await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    return await run_in_threadpool(detector.analyse, img, conf, multiscale)


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...), conf: Optional[float] = Query(None, ge=0.05, le=0.95)):
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        path = tmp.name

    def run():
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise ValueError("No se pudo abrir el video.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        samples, idx = [], 0
        while len(samples) < VIDEO_MAX_SAMPLES:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % VIDEO_STRIDE == 0:
                r = detector.analyse(frame, conf)
                samples.append({
                    "frame": idx,
                    "t": round(idx / fps, 2),
                    "verdict": r["verdict"],
                    "missing": r["missing"],
                    "summary": r["summary"],
                    "boxes": r["boxes"],
                    "image_size": r["image_size"],
                })
            idx += 1
        cap.release()
        return fps, total or idx, samples

    try:
        fps, total, samples = await run_in_threadpool(run)
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        os.unlink(path)

    verdicts = Counter(s["verdict"] for s in samples)
    missing = Counter(m for s in samples for m in s["missing"])
    with_people = [s for s in samples if s["verdict"] != "sin_personas"]
    return {
        "fps": fps,
        "total_frames": total,
        "analysed_frames": len(samples),
        "stride": VIDEO_STRIDE,
        "verdicts": dict(verdicts),
        "compliance_rate": round(verdicts.get("cumple", 0) / len(with_people), 3) if with_people else None,
        "missing_frequency": {m: {"es": ES[m], "frames": n} for m, n in missing.most_common()},
        "samples": samples,
    }


@app.post("/explain")
async def explain_detection(
    file: UploadFile = File(...),
    method: str = Query("occlusion", pattern="^(gradcam|eigencam|occlusion)$"),
    cls: Optional[str] = Query(None, description="Clase de la detección a explicar"),
    x1: Optional[float] = None, y1: Optional[float] = None,
    x2: Optional[float] = None, y2: Optional[float] = None,
    grid: Optional[int] = Query(None, ge=4, le=16),
):
    """Explica UNA detección. Sin caja, explica la ausencia de EPP más segura
    (o la detección más segura si no hay ausencias)."""
    try:
        img = detector.bytes_to_image(await file.read())
    except ValueError as e:
        raise HTTPException(400, str(e))
    box = [x1, y1, x2, y2] if None not in (x1, y1, x2, y2) else None
    out = await run_in_threadpool(xai.explain, img, method, cls, box, grid or OCCLUSION_GRID)
    if "error" in out:
        raise HTTPException(422, out["error"])
    return out


@app.websocket("/ws")
async def ws_detect(ws: WebSocket):
    """Webcam: el cliente envía cada fotograma como JPEG binario y recibe el análisis en JSON."""
    await ws.accept()
    try:
        while True:
            data = await ws.receive_bytes()
            try:
                img = detector.bytes_to_image(data)
                await ws.send_json(await run_in_threadpool(detector.analyse, img, None))
            except ValueError as e:
                await ws.send_json({"error": str(e)})
    except WebSocketDisconnect:
        pass


# ── Frontend compilado (web/dist), servido en la misma URL que la API ─────
WEB_DIST = BASE_DIR.parent / "web" / "dist"
if WEB_DIST.exists():
    app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIST / "index.html")
