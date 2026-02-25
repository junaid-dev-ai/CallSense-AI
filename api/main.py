"""
Call Center Analytics – FastAPI REST API
==========================================
Endpoints:
  POST /api/v1/analyse          – Upload audio → full analysis
  POST /api/v1/analyse/text     – Analyse raw transcript text
  GET  /api/v1/calls            – List all processed calls
  GET  /api/v1/calls/{call_id}  – Get single call result
  GET  /api/v1/calls/{call_id}/segments  – Segment timeline
  GET  /api/v1/stats            – Aggregate dashboard statistics
  GET  /health                  – Health check
  GET  /health/ready            – Readiness (platform loaded)
  WebSocket /ws/progress/{job_id} – Real-time transcription progress
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import (
    BackgroundTasks, FastAPI, File, Form, HTTPException,
    UploadFile, WebSocket, WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

log = logging.getLogger("api")

# ─── Settings ────────────────────────────────────────────────────────────────
UPLOAD_DIR  = Path(os.getenv("UPLOAD_DIR", "data/uploads"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "data/processed"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".mp4", ".m4a", ".ogg", ".flac", ".webm"}
MAX_FILE_SIZE_MB   = int(os.getenv("MAX_FILE_SIZE_MB", "200"))

# ─── In-memory stores ─────────────────────────────────────────────────────────
_results: dict[str, dict]  = {}
_jobs:    dict[str, dict]  = {}   # job_id → progress info
_ws_connections: dict[str, WebSocket] = {}

# ─── Platform singleton ───────────────────────────────────────────────────────
_platform = None


def get_platform():
    global _platform
    if _platform is None:
        from src.orchestrator import AnalyticsPlatform
        _platform = AnalyticsPlatform(
            model_size=os.getenv("WHISPER_MODEL", "base"),
            force_mock=os.getenv("FORCE_MOCK", "false").lower() == "true",
            hf_token=os.getenv("HF_TOKEN", ""),
        )
    return _platform


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting up AnalyticsPlatform…")
    get_platform()
    log.info("Platform ready.")
    yield
    log.info("Shutting down.")


# ─── App ─────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Call Center Speech Analytics API",
    description="Transcription · Diarization · Emotion · NLP Intelligence",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Schemas ──────────────────────────────────────────────────────────────────

class TextAnalysisRequest(BaseModel):
    text:     str = Field(..., min_length=10, max_length=50_000)
    call_id:  Optional[str] = None
    language: Optional[str] = "en"


class AnalysisResponse(BaseModel):
    call_id:             str
    status:              str
    processing_time_sec: float
    transcription: dict
    analysis: dict


# ─── Background processing ────────────────────────────────────────────────────

async def _notify_progress(job_id: str, pct: int, message: str):
    _jobs[job_id] = {"pct": pct, "message": message}
    ws = _ws_connections.get(job_id)
    if ws:
        try:
            await ws.send_json({"job_id": job_id, "pct": pct, "message": message})
        except Exception:
            pass


def _process_audio_sync(job_id: str, audio_path: str, call_id: str,
                         language: Optional[str], num_speakers: Optional[int]):
    """Synchronous processing to run in a thread pool."""
    platform = get_platform()
    result   = platform.process_audio(
        audio_path=audio_path,
        call_id=call_id,
        language=language,
        num_speakers=num_speakers,
    )
    result_dict = result.to_dict()
    _results[call_id] = result_dict
    result.save_json(RESULTS_DIR / f"{call_id}.json")
    _jobs[job_id]["status"] = "complete"
    return result_dict


async def _background_process(job_id: str, audio_path: str, call_id: str,
                               language: Optional[str], num_speakers: Optional[int]):
    """Async wrapper with progress notifications."""
    try:
        await _notify_progress(job_id, 5, "Audio uploaded, starting transcription…")
        await asyncio.sleep(0.1)

        await _notify_progress(job_id, 20, "Transcribing audio…")
        loop   = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, _process_audio_sync,
            job_id, audio_path, call_id, language, num_speakers,
        )

        await _notify_progress(job_id, 90, "Finalising NLP analysis…")
        await asyncio.sleep(0.2)
        await _notify_progress(job_id, 100, "Complete")

    except Exception as e:
        log.error("Processing failed for job %s: %s", job_id, e)
        _jobs[job_id] = {"pct": -1, "message": str(e), "status": "failed"}
        raise


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/health/ready")
async def readiness():
    platform = get_platform()
    return {
        "ready":  True,
        "backends": {
            "transcription": platform.transcriber.backend,
            "diarization":   platform.diarizer.backend,
            "emotion":       platform.emotion_engine.backend,
        },
    }


@app.post("/api/v1/analyse", response_model=None)
async def analyse_audio(
    background_tasks: BackgroundTasks,
    file:         UploadFile = File(...),
    language:     Optional[str]  = Form(None),
    num_speakers: Optional[int]  = Form(None),
    call_id:      Optional[str]  = Form(None),
    async_mode:   bool           = Form(False),
):
    """Upload an audio file for full speech analytics processing."""
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format: {ext}. Allowed: {ALLOWED_EXTENSIONS}")

    # Size check (streaming)
    content = await file.read()
    if len(content) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_FILE_SIZE_MB} MB limit")

    call_id = call_id or str(uuid.uuid4())[:8]
    job_id  = str(uuid.uuid4())
    save_path = UPLOAD_DIR / f"{call_id}{ext}"

    with open(save_path, "wb") as f:
        f.write(content)

    log.info("Saved %s (%d bytes) → %s", file.filename, len(content), save_path)
    _jobs[job_id] = {"pct": 0, "message": "Queued", "status": "processing", "call_id": call_id}

    if async_mode:
        background_tasks.add_task(
            _background_process, job_id, str(save_path), call_id, language, num_speakers
        )
        return JSONResponse({"job_id": job_id, "call_id": call_id, "status": "processing"}, status_code=202)

    # Synchronous (default)
    result = _process_audio_sync(job_id, str(save_path), call_id, language, num_speakers)
    return JSONResponse(result, status_code=200)


@app.post("/api/v1/analyse/text")
async def analyse_text(req: TextAnalysisRequest):
    """Analyse a raw transcript text (no audio required)."""
    call_id = req.call_id or str(uuid.uuid4())[:8]

    # Build synthetic segment from full text
    from src.transcription.engine import Segment
    seg = Segment(id=0, start=0.0, end=60.0, text=req.text, speaker="SPEAKER_00")

    platform = get_platform()
    emotion  = platform.emotion_engine.detect(req.text)
    seg.emotion = emotion.primary_emotion

    analysis = platform.nlp.analyse_call(
        call_id=call_id,
        segments=[seg],
        full_text=req.text,
        duration_seconds=60.0,
    )

    result = {
        "call_id": call_id,
        "status":  "complete",
        "analysis": analysis.to_dict(),
    }
    _results[call_id] = result
    return JSONResponse(result)


@app.get("/api/v1/calls")
async def list_calls(limit: int = 50, offset: int = 0):
    """Return a list of all processed calls with summary metrics."""
    calls = []
    for call_id, data in list(_results.items())[offset : offset + limit]:
        a = data.get("analysis", {})
        calls.append({
            "call_id":    call_id,
            "duration":   data.get("transcription", {}).get("duration", 0),
            "language":   data.get("transcription", {}).get("language", "en"),
            "topics":     a.get("topics", []),
            "csat":       a.get("csat", 0),
            "sentiment":  a.get("overall_sentiment", {}).get("label", "neutral"),
            "escalation": a.get("escalation_risk", 0),
            "resolution": a.get("resolution_detected", False),
        })
    return {"total": len(_results), "calls": calls}


@app.get("/api/v1/calls/{call_id}")
async def get_call(call_id: str):
    """Return full analysis for a specific call."""
    if call_id not in _results:
        raise HTTPException(404, f"Call '{call_id}' not found")
    return _results[call_id]


@app.get("/api/v1/calls/{call_id}/segments")
async def get_segments(call_id: str):
    """Return enriched segment timeline for a call."""
    if call_id not in _results:
        raise HTTPException(404, f"Call '{call_id}' not found")
    segs = _results[call_id].get("transcription", {}).get("segments", [])
    return {"call_id": call_id, "segments": segs}


@app.get("/api/v1/stats")
async def aggregate_stats():
    """Aggregate statistics across all processed calls."""
    if not _results:
        return {"total_calls": 0}

    csats, sentiments, escalations, durations = [], [], [], []
    topic_counts: dict[str, int] = {}
    emotion_counts: dict[str, int] = {}

    for data in _results.values():
        a = data.get("analysis", {})
        csats.append(a.get("csat", 5))
        escalations.append(a.get("escalation_risk", 0))
        durations.append(data.get("transcription", {}).get("duration", 0))
        s = a.get("overall_sentiment", {}).get("label", "neutral")
        sentiments.append(s)
        for t in a.get("topics", []):
            topic_counts[t] = topic_counts.get(t, 0) + 1
        for seg in data.get("analysis", {}).get("segment_sentiments", []):
            em = seg.get("emotion", "neutral")
            if em:
                emotion_counts[em] = emotion_counts.get(em, 0) + 1

    sent_dist = {}
    for s in sentiments:
        sent_dist[s] = sent_dist.get(s, 0) + 1

    total = len(_results)
    return {
        "total_calls":       total,
        "avg_csat":          round(np.mean(csats), 2),
        "avg_escalation":    round(np.mean(escalations), 3),
        "avg_duration_sec":  round(np.mean(durations), 1),
        "resolution_rate":   round(sum(
            1 for d in _results.values() if d.get("analysis", {}).get("resolution_detected", False)
        ) / total, 3),
        "sentiment_distribution": sent_dist,
        "top_topics":  sorted(topic_counts.items(), key=lambda x: -x[1])[:8],
        "emotion_distribution": emotion_counts,
    }


@app.get("/api/v1/jobs/{job_id}")
async def job_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Job not found")
    return _jobs[job_id]


# ─── WebSocket progress ───────────────────────────────────────────────────────

@app.websocket("/ws/progress/{job_id}")
async def ws_progress(websocket: WebSocket, job_id: str):
    await websocket.accept()
    _ws_connections[job_id] = websocket
    try:
        while True:
            job = _jobs.get(job_id, {})
            await websocket.send_json(job)
            if job.get("pct", 0) >= 100 or job.get("status") == "failed":
                break
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass
    finally:
        _ws_connections.pop(job_id, None)
