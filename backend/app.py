"""
app.py — FastAPI main application for RAIL-SENSE CBC Coupler Inspection System
"""

import os
import uuid
import json
import shutil
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

import backend.database as db
import backend.model_manager as mm
import backend.openrouter_analyzer as ora

# ─────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent   # C:\Users\vinee\Downloads\cbc_image\

# Absolute paths — always resolved from the actual file location
DATASET_PATH = PROJECT_ROOT / "cbc_image"              # …/cbc_image/cbc_image/
UPLOAD_DIR   = PROJECT_ROOT / "uploads"
MODEL_PATH   = PROJECT_ROOT / "backend" / "coupler_model.pth"
DB_PATH      = PROJECT_ROOT / "backend" / "railsense.db"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Expose as env vars so sub-modules (model_manager, database) use same paths
os.environ["MODEL_PATH"]   = str(MODEL_PATH)
os.environ["DATASET_PATH"] = str(DATASET_PATH)
os.environ["DB_PATH"]      = str(DB_PATH)

db.init_db()
db.index_dataset(str(DATASET_PATH))

app = FastAPI(
    title="RAIL-SENSE CBC Coupler Inspection API",
    version="1.0.0",
    description="AI-powered inspection system for Indian Railways LHB coach CBC couplers",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend static files
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Serve uploaded images
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

# Serve dataset images
app.mount("/dataset", StaticFiles(directory=str(DATASET_PATH)), name="dataset")


# ─────────────────────────────────────────────────────────────
# Root — serve the frontend dashboard
# ─────────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


# ─────────────────────────────────────────────────────────────
# POST /api/analyze
# ─────────────────────────────────────────────────────────────
@app.post("/api/analyze")
async def analyze_image(
    file:           UploadFile = File(...),
    coach_number:   str = Form(""),
    coach_type:     str = Form("LHB"),
    depot:          str = Form(""),
    zone:           str = Form(""),
    inspector_name: str = Form(""),
    notes:          str = Form(""),
    ai_model:       str = Form("balanced"),   # fastest / balanced / standard / vision
    use_ai:         str = Form("true"),
):
    # ── Save uploaded image ──────────────────────────────────
    ext  = Path(file.filename).suffix or ".jpg"
    uid  = uuid.uuid4().hex[:12]
    fname = f"{uid}{ext}"
    save_path = UPLOAD_DIR / fname
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    pil_img = Image.open(save_path).convert("RGB")

    # ── Local CNN inference + Grad-CAM bbox ─────────────────
    cnn_result = mm.infer(pil_img)

    # ── OpenRouter AI analysis (optional) ───────────────────
    coach_meta = {
        "coach_number":  coach_number,
        "coach_type":    coach_type,
        "depot":         depot,
        "zone":          zone,
        "inspector_name": inspector_name,
    }

    ai_result = {}
    if use_ai.lower() == "true":
        ai_result = ora.analyze(
            cnn_result=cnn_result,
            coach_meta=coach_meta,
            model_key=ai_model,
            pil_img=pil_img if ai_model == "vision" else None,
        )

    # ── Decide final status (CNN wins if AI errors) ─────────
    final_status = ai_result.get("ai_status") or cnn_result["status"]
    final_bbox   = ai_result.get("ai_bbox") or cnn_result.get("bbox")

    # ── Save to DB ───────────────────────────────────────────
    inspection_id = db.save_inspection({
        "created_at":     datetime.now().isoformat(),
        "coach_number":   coach_number,
        "coach_type":     coach_type,
        "depot":          depot,
        "zone":           zone,
        "inspector_name": inspector_name,
        "image_path":     f"/uploads/{fname}",
        "status":         final_status,
        "confidence":     cnn_result["confidence"],
        "defect_score":   cnn_result["defect_score"],
        "rust_level":     cnn_result["rust_level"],
        "alignment_ok":   cnn_result["alignment_ok"],
        "bbox":           final_bbox,
        "ai_model":       ai_result.get("ai_model", ""),
        "ai_diagnosis":   ai_result.get("ai_diagnosis", ""),
        "ai_checklist":   ai_result.get("ai_checklist", {}),
        "ai_action":      ai_result.get("ai_action", ""),
        "notes":          notes,
    })

    return JSONResponse({
        "id":             inspection_id,
        "status":         final_status,
        "confidence":     cnn_result["confidence"],
        "defect_score":   cnn_result["defect_score"],
        "normal_score":   cnn_result["normal_score"],
        "rust_level":     cnn_result["rust_level"],
        "edge_density":   cnn_result["edge_density"],
        "alignment_ok":   cnn_result["alignment_ok"],
        "bbox":           final_bbox,
        "image_url":      f"/uploads/{fname}",
        "ai_model":       ai_result.get("ai_model", ""),
        "ai_checklist":   ai_result.get("ai_checklist", {}),
        "ai_diagnosis":   ai_result.get("ai_diagnosis", ""),
        "risk_assessment": ai_result.get("risk_assessment", ""),
        "ai_action":      ai_result.get("ai_action", ""),
        "final_decision": ai_result.get("final_decision", final_status),
        "workshop_code":  ai_result.get("workshop_code", "NONE"),
        "created_at":     datetime.now().isoformat(),
    })


# ─────────────────────────────────────────────────────────────
# GET /api/history
# ─────────────────────────────────────────────────────────────
@app.get("/api/history")
async def get_history(limit: int = 50):
    rows = db.get_all_inspections(limit=limit)
    return JSONResponse(rows)


# ─────────────────────────────────────────────────────────────
# GET /api/stats
# ─────────────────────────────────────────────────────────────
@app.get("/api/stats")
async def get_stats():
    return JSONResponse(db.get_stats())


# ─────────────────────────────────────────────────────────────
# GET /api/inspection/{id}
# ─────────────────────────────────────────────────────────────
@app.get("/api/inspection/{inspection_id}")
async def get_inspection(inspection_id: int):
    row = db.get_inspection_by_id(inspection_id)
    if not row:
        raise HTTPException(status_code=404, detail="Inspection not found")
    return JSONResponse(row)


# ─────────────────────────────────────────────────────────────
# GET /api/dataset
# ─────────────────────────────────────────────────────────────
@app.get("/api/dataset")
async def get_dataset(label: str = None):
    images = db.get_dataset_images(label=label)
    # Convert file paths to URL-accessible paths
    for img in images:
        try:
            rel_path = Path(img["filepath"]).relative_to(DATASET_PATH)
            img["url"] = f"/dataset/{rel_path.as_posix()}"
        except Exception:
            rel = img["filepath"].replace("\\", "/")
            parts = rel.split("cbc_image/")
            if len(parts) >= 2:
                img["url"] = f"/dataset/{parts[-1]}"
            else:
                img["url"] = rel
    return JSONResponse(images)


# ─────────────────────────────────────────────────────────────
# POST /api/train
# ─────────────────────────────────────────────────────────────
_training_status = {"running": False, "log": [], "done": False, "error": None}

def _run_training():
    global _training_status
    _training_status["running"] = True
    _training_status["log"]     = []
    _training_status["done"]    = False
    _training_status["error"]   = None
    try:
        def cb(msg):
            _training_status["log"].append(msg)
        mm._model_cache = None   # clear cached model
        mm.train_model(epochs=30, progress_cb=cb)
        mm._model_cache = None   # reload after training
        mm.load_model()
        _training_status["done"] = True
    except Exception as e:
        _training_status["error"] = str(e)
    finally:
        _training_status["running"] = False

@app.post("/api/train")
async def trigger_training(background_tasks: BackgroundTasks):
    global _training_status
    if _training_status["running"]:
        return JSONResponse({"message": "Training already in progress"}, status_code=409)
    background_tasks.add_task(_run_training)
    return JSONResponse({"message": "Training started in background"})

@app.get("/api/train/status")
async def training_status():
    return JSONResponse(_training_status)


# ─────────────────────────────────────────────────────────────
# GET /api/models
# ─────────────────────────────────────────────────────────────
@app.get("/api/models")
async def get_models():
    return JSONResponse({
        "free_models": ora.FREE_MODELS,
        "default": os.getenv("DEFAULT_MODEL", "openai/gpt-oss-20b:free"),
        "local_model_exists": os.path.exists(mm.MODEL_PATH),
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
