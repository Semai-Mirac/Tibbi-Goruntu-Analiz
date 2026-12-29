"""python -m uvicorn app.main:app --host 127.0.0.1 --port 8000"""
import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from triyaj.config import DISCLAIMER, REPORTS, TASKS
from triyaj.inference import BadImage, Triage

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 20 * 1024 * 1024
state = {}


@asynccontextmanager
async def lifespan(_):
    state["triage"] = Triage()
    yield
    state.clear()


app = FastAPI(title="Tıbbi görüntü triyajı", description=DISCLAIMER, lifespan=lifespan)


@app.middleware("http")
async def headers(request, call_next):
    r = await call_next(request)
    r.headers["Cache-Control"] = "no-store"
    r.headers["X-Content-Type-Options"] = "nosniff"
    if not request.url.path.startswith(("/docs", "/openapi")):
        r.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data: blob:"
    return r


def data_url(img, ext):
    ok, buf = cv2.imencode(ext, img)
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf).decode()


def heat_png(cam):
    """Turuncu-sari tek yonlu olcek; dusuk degerler saydam, alttaki goruntu gorunur kalir."""
    c = np.clip(cam, 0, 1)[..., None]
    lo, hi = np.array([20, 60, 214.0]), np.array([90, 225, 255.0])  # BGR
    bgr = lo + (hi - lo) * c
    return np.concatenate([bgr, 255 * np.clip((c - 0.15) / 0.6, 0, 1)], 2).astype(np.uint8)


@app.get("/api/modules")
def modules():
    out = []
    for n, t in TASKS.items():
        rep = REPORTS / f"{n}.json"
        out.append(dict(id=n, title=t.title, ready=n in state["triage"].models,
                        prova=n in state["triage"].models and state["triage"].models[n][1].get("prova", False),
                        report=json.loads(rep.read_text(encoding="utf-8"))["triyaj"] if rep.exists() else None))
    return dict(modules=out, disclaimer=DISCLAIMER)


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...), task: str = Form(...), group: str = Form("default")):
    """Goruntu saklanmaz. (1 MB ustu yuklemeler islem suresince gecici dosyada durabilir, istek bitince silinir.)"""
    if task not in TASKS:
        raise HTTPException(422, "Bilinmeyen modül.")
    if task not in state["triage"].models:
        raise HTTPException(503, "Bu modülün modeli henüz hazır değil.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Dosya 20 MB'tan büyük olamaz.")
    try:
        r = state["triage"].analyze(data, task, group)
    except BadImage as e:
        raise HTTPException(422, str(e))
    r["image"] = data_url(cv2.cvtColor(r["image"], cv2.COLOR_RGB2BGR), ".jpg")
    if "cam" in r:
        r["cam"] = data_url(heat_png(r["cam"]), ".png")
    return r


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
