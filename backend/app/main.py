import os
import uuid
import time
import json
import base64
import asyncio
import shutil
from pathlib import Path
from datetime import datetime
from typing import Optional, List

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app.detector import YOLODetector
from app.database import Database
from app.models import DetectionSession, DetectionResult

# ─── App Init ────────────────────────────────────────────────────────────────
app = FastAPI(title="VisionAI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Directories ─────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

# ─── Singletons ──────────────────────────────────────────────────────────────
detector = YOLODetector()
db       = Database()

# ─── Mount static results ────────────────────────────────────────────────────
app.mount("/results", StaticFiles(directory=str(RESULT_DIR)), name="results")

# ═════════════════════════════════════════════════════════════════════════════
# SCHEMAS
# ═════════════════════════════════════════════════════════════════════════════
class ChatRequest(BaseModel):
    session_id: str
    message: str

class ConfidenceUpdate(BaseModel):
    session_id: str
    confidence: float


# ═════════════════════════════════════════════════════════════════════════════
# HEALTH
# ═════════════════════════════════════════════════════════════════════════════
@app.get("/api/health")
async def health():
    return {"status": "ok", "model": detector.model_name, "timestamp": datetime.utcnow().isoformat()}


# ═════════════════════════════════════════════════════════════════════════════
# UPLOAD & DETECT
# ═════════════════════════════════════════════════════════════════════════════
@app.post("/api/upload")
async def upload_file(
    file: UploadFile = File(...),
    model: str       = Form("yolov8n"),
    confidence: float = Form(0.5),
    iou: float       = Form(0.45),
):
    session_id = str(uuid.uuid4())
    ext        = Path(file.filename).suffix.lower()
    save_path  = UPLOAD_DIR / f"{session_id}{ext}"

    # Save uploaded file
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Switch model if requested
    detector.load_model(model)

    is_video = ext in [".mp4", ".avi", ".mov", ".webm", ".mkv"]

    if is_video:
        result = await process_video(session_id, save_path, confidence, iou)
    else:
        result = await process_image(session_id, save_path, confidence, iou)

    # Persist to DB
    db.save_session(session_id, {
        "filename":   file.filename,
        "type":       "video" if is_video else "image",
        "model":      model,
        "confidence": confidence,
        "iou":        iou,
        "created_at": datetime.utcnow().isoformat(),
        **result,
    })

    return JSONResponse({"session_id": session_id, **result})


async def process_image(session_id: str, path: Path, conf: float, iou: float):
    img        = cv2.imread(str(path))
    detections = detector.detect(img, conf, iou)
    out_path   = RESULT_DIR / f"{session_id}_result.jpg"

    annotated  = detector.draw_boxes(img.copy(), detections)
    cv2.imwrite(str(out_path), annotated)

    summary    = build_summary(detections)
    return {
        "type":       "image",
        "result_url": f"/results/{session_id}_result.jpg",
        "detections": detections,
        "summary":    summary,
        "stats":      compute_stats(detections),
    }


async def process_video(session_id: str, path: Path, conf: float, iou: float):
    cap       = cv2.VideoCapture(str(path))
    fps       = cap.get(cv2.CAP_PROP_FPS) or 25
    width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path  = RESULT_DIR / f"{session_id}_result.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    all_detections = []
    timeline       = []
    frame_idx      = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run every 3rd frame to save time; copy result to skipped frames
        if frame_idx % 3 == 0:
            dets = detector.detect(frame, conf, iou)
            last_dets = dets
        else:
            dets = last_dets if frame_idx > 0 else []

        annotated = detector.draw_boxes(frame.copy(), dets)
        writer.write(annotated)

        if frame_idx % 30 == 0 and dets:
            ts = frame_idx / fps
            timeline.append({
                "time":       round(ts, 2),
                "time_str":   seconds_to_hms(ts),
                "objects":    [d["class"] for d in dets],
                "count":      len(dets),
            })
        all_detections.extend(dets)
        frame_idx += 1

    cap.release()
    writer.release()

    summary = build_summary(all_detections)
    return {
        "type":       "video",
        "result_url": f"/results/{session_id}_result.mp4",
        "detections": all_detections[:200],          # cap payload size
        "timeline":   timeline,
        "summary":    summary,
        "stats":      compute_stats(all_detections),
        "total_frames": frame_idx,
    }


# ═════════════════════════════════════════════════════════════════════════════
# WEBSOCKET  –  Live camera detection
# ═════════════════════════════════════════════════════════════════════════════
@app.websocket("/ws/live")
async def live_detection(ws: WebSocket):
    await ws.accept()
    conf = 0.5
    try:
        while True:
            data = await ws.receive_text()
            payload = json.loads(data)

            # Client can update conf mid-stream
            if "confidence" in payload:
                conf = float(payload["confidence"])

            if "frame" in payload:
                # Decode base64 JPEG from browser
                img_data = base64.b64decode(payload["frame"])
                nparr    = np.frombuffer(img_data, np.uint8)
                frame    = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is None:
                    await ws.send_text(json.dumps({"error": "bad frame"}))
                    continue

                t0         = time.time()
                detections = detector.detect(frame, conf)
                annotated  = detector.draw_boxes(frame.copy(), detections)
                elapsed    = time.time() - t0

                # Encode annotated frame back to base64
                _, buf     = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
                b64_frame  = base64.b64encode(buf).decode()

                await ws.send_text(json.dumps({
                    "frame":      b64_frame,
                    "detections": detections,
                    "fps":        round(1.0 / max(elapsed, 0.001)),
                }))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await ws.send_text(json.dumps({"error": str(e)}))
        except:
            pass


# ═════════════════════════════════════════════════════════════════════════════
# HISTORY
# ═════════════════════════════════════════════════════════════════════════════
@app.get("/api/history")
async def get_history(limit: int = 20, skip: int = 0):
    sessions = db.get_sessions(limit=limit, skip=skip)
    return {"sessions": sessions, "total": db.count_sessions()}


@app.get("/api/history/{session_id}")
async def get_session(session_id: str):
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    return session


@app.delete("/api/history/{session_id}")
async def delete_session(session_id: str):
    db.delete_session(session_id)
    return {"deleted": session_id}


# ═════════════════════════════════════════════════════════════════════════════
# AI CHAT  –  Simple RAG over detection results
# ═════════════════════════════════════════════════════════════════════════════
@app.post("/api/chat")
async def chat(req: ChatRequest):
    session = db.get_session(req.session_id)
    if not session:
        raise HTTPException(404, "Session not found")

    answer = generate_chat_answer(req.message, session)
    return {"answer": answer}


def generate_chat_answer(question: str, session: dict) -> str:
    """Rule-based + stats chat; swap in an LLM call here for production."""
    q     = question.lower()
    stats = session.get("stats", {})
    tl    = session.get("timeline", [])

    if any(w in q for w in ["how many people", "person", "persons", "people"]):
        cnt = stats.get("class_counts", {}).get("person", 0)
        return f"I detected <b>{cnt}</b> person instance(s) across the analysis."

    if any(w in q for w in ["car", "vehicle", "truck"]):
        cnt = sum(stats.get("class_counts", {}).get(c, 0) for c in ["car","truck","bus","motorcycle"])
        return f"There were <b>{cnt}</b> vehicle detections (car, truck, bus, motorcycle combined)."

    if any(w in q for w in ["when", "first", "appear", "enter"]):
        for item in tl:
            objs = item.get("objects", [])
            for w in ["car","truck","person","bicycle"]:
                if w in q and w in objs:
                    return f"A <b>{w}</b> first appeared at <b>{item['time_str']}</b>."
        return "I couldn't find a specific timestamp for that. Try asking about 'car' or 'person'."

    if any(w in q for w in ["confidence", "accuracy", "score"]):
        avg = stats.get("avg_confidence", 0)
        return f"The average confidence score across all detections was <b>{avg:.1%}</b>."

    if any(w in q for w in ["total", "count", "how many"]):
        total = stats.get("total_detections", 0)
        return f"There were <b>{total}</b> total detections in this session."

    if any(w in q for w in ["class", "object", "type", "kind"]):
        counts = stats.get("class_counts", {})
        parts  = [f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda x: -x[1])[:6]]
        return "Detected classes — " + ", ".join(parts) + "."

    if "summary" in q:
        return session.get("summary", "No summary available.")

    return (
        f"This session analysed <b>{session.get('filename','unknown')}</b> "
        f"using <b>{session.get('model','yolov8n')}</b>. "
        f"Total detections: <b>{stats.get('total_detections',0)}</b>. "
        f"Average confidence: <b>{stats.get('avg_confidence',0):.1%}</b>. "
        "Ask me about specific objects, timestamps, or confidence scores!"
    )


# ═════════════════════════════════════════════════════════════════════════════
# EXPORT
# ═════════════════════════════════════════════════════════════════════════════
@app.get("/api/export/csv/{session_id}")
async def export_csv(session_id: str):
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(404)

    rows  = ["frame,class,confidence,x1,y1,x2,y2,timestamp"]
    for i, d in enumerate(session.get("detections", [])):
        b = d.get("bbox", [0,0,0,0])
        rows.append(f"{i},{d.get('class','?')},{d.get('confidence',0):.3f},{b[0]},{b[1]},{b[2]},{b[3]},{session.get('created_at','')}")

    csv_path = RESULT_DIR / f"{session_id}_export.csv"
    csv_path.write_text("\n".join(rows))
    return FileResponse(str(csv_path), media_type="text/csv", filename=f"detections_{session_id[:8]}.csv")


@app.get("/api/export/json/{session_id}")
async def export_json(session_id: str):
    session = db.get_session(session_id)
    if not session:
        raise HTTPException(404)

    json_path = RESULT_DIR / f"{session_id}_export.json"
    json_path.write_text(json.dumps(session, indent=2))
    return FileResponse(str(json_path), media_type="application/json", filename=f"report_{session_id[:8]}.json")


@app.get("/api/export/video/{session_id}")
async def export_video(session_id: str):
    video_path = RESULT_DIR / f"{session_id}_result.mp4"
    if not video_path.exists():
        raise HTTPException(404, "Processed video not found")
    return FileResponse(str(video_path), media_type="video/mp4", filename=f"detected_{session_id[:8]}.mp4")


# ═════════════════════════════════════════════════════════════════════════════
# MODELS endpoint
# ═════════════════════════════════════════════════════════════════════════════
@app.get("/api/models")
async def list_models():
    return {"models": ["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"]}


@app.post("/api/models/switch")
async def switch_model(body: dict):
    model = body.get("model", "yolov8n")
    detector.load_model(model)
    return {"active_model": detector.model_name}


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def seconds_to_hms(s: float) -> str:
    h = int(s // 3600); m = int((s % 3600) // 60); sec = int(s % 60)
    return f"{h:02}:{m:02}:{sec:02}"


def build_summary(detections: list) -> str:
    if not detections:
        return "No objects were detected."
    counts: dict = {}
    for d in detections:
        counts[d["class"]] = counts.get(d["class"], 0) + 1
    parts = [f"{v} {k}{'s' if v>1 else ''}" for k, v in sorted(counts.items(), key=lambda x: -x[1])[:5]]
    return "This media contains " + ", ".join(parts) + "."


def compute_stats(detections: list) -> dict:
    if not detections:
        return {"total_detections": 0, "class_counts": {}, "avg_confidence": 0.0, "unique_classes": 0}
    counts: dict = {}
    confs = []
    for d in detections:
        counts[d["class"]] = counts.get(d["class"], 0) + 1
        confs.append(d.get("confidence", 0))
    return {
        "total_detections": len(detections),
        "class_counts":     counts,
        "avg_confidence":   sum(confs) / len(confs),
        "unique_classes":   len(counts),
    }
