"""HITL web tool to review and correct DayZ player-marker labels.

Run from the project root:
    uv run python tools/review_server.py
then open http://127.0.0.1:9000

Reviews the training_set/ folder: originals appear in the queue, their derived
<rot>-<stem> rotated copies only in the linked strip. The detector is run once
per original and cached to tools/review_cache.json (the first /api/queue call
over the full set takes a minute; later calls are instant). Postponed images
are moved to sources_postponed/.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `python tools/review_server.py` to import the sibling core module.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

import review_core as rc

app = FastAPI(title="DayZ marker review")
UI = Path(__file__).resolve().parent / "review_ui.html"

# In-memory state, loaded once and flushed to disk on every mutation.
CACHE = rc.load_cache()


class LabelPayload(BaseModel):
    present: bool = True
    x: int | None = None
    y: int | None = None
    angle_deg: float | None = None
    confidence: float = 1.0
    note: str = ""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return UI.read_text()


@app.get("/api/queue")
def queue():
    items = rc.build_queue(CACHE)
    rc.save_cache(CACHE)   # persist any freshly-computed detections
    counts = {}
    for it in items:
        counts[it["status"]] = counts.get(it["status"], 0) + 1
    return {"count": len(items), "counts": counts, "items": items}


@app.get("/api/image/{stem}")
def image(stem: str):
    for png in (rc.SRC / f"{stem}.png", rc.DROPPED / f"{stem}.png",
                rc.POSTPONED / f"{stem}.png", rc.ROTATED / f"{stem}.png"):
        if png.exists():
            return FileResponse(png)
    raise HTTPException(404, "image not found")


@app.get("/api/rotations/{stem}")
def rotations(stem: str):
    return {"items": rc.rotations_of(stem)}


@app.post("/api/approve/{stem}")
def approve(stem: str, payload: LabelPayload):
    sidecar = rc.save_label(stem, payload.model_dump(), CACHE)
    return {"ok": True, "sidecar": sidecar}


@app.post("/api/drop/{stem}")
def drop(stem: str):
    sidecar = rc.drop_image(stem, CACHE)
    return {"ok": True, "sidecar": sidecar}


@app.post("/api/postpone/{stem}")
def postpone(stem: str):
    rc.postpone(stem)
    return {"ok": True}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9000)
