"""Verification UI for the trained NN player detector: upload a minimap
screenshot, see where the model thinks the player is.

Run from the project root:
    uv run python tools/verify_server.py [--model PATH] [--threshold F] [--port N]
then open http://127.0.0.1:9001 (the review server owns 9000).

The calibrated confidence threshold is read from the ONNX sidecar JSON written
by training/export_onnx.py (models/player_detector.json); CLI flags override.
Multipart is parsed by hand — python-multipart is not a dependency.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from dayz_minimap.detector import Detection
from dayz_minimap.nn_detector import CONF_THRESHOLD, detect_player_nn

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "player_detector.onnx"
UI = Path(__file__).resolve().parent / "verify_ui.html"


def load_sidecar_threshold(model_path: str | Path, fallback: float = CONF_THRESHOLD) -> float:
    """Calibrated conf_threshold from the JSON next to the .onnx (same stem)."""
    sidecar = Path(model_path).with_suffix(".json")
    if sidecar.exists():
        return float(json.loads(sidecar.read_text()).get("conf_threshold", fallback))
    return fallback


def detection_to_response(det: Detection | None) -> dict:
    """Detection (image-angle convention) -> JSON payload incl. compass bearing."""
    if det is None or not det.present:
        return {"present": False}
    return {
        "present": True,
        "x": det.x,
        "y": det.y,
        "angle_image_deg": det.angle,
        "bearing_deg": (det.angle + 90.0) % 360.0,
        "confidence": det.confidence,
        "width": det.width,
        "height": det.height,
    }


def parse_multipart(body: bytes, content_type: str) -> bytes | None:
    """First file payload from a multipart/form-data body, else None."""
    if "boundary=" not in content_type:
        return None
    boundary = content_type.split("boundary=", 1)[1].split(";", 1)[0].strip().strip('"')
    for part in body.split(b"--" + boundary.encode())[1:-1]:
        head, sep, payload = part.partition(b"\r\n\r\n")
        if sep and b"filename=" in head:
            return payload.removesuffix(b"\r\n")
    return None


app = FastAPI(title="DayZ player detection verify")
CONFIG = {"model": str(DEFAULT_MODEL), "threshold": load_sidecar_threshold(DEFAULT_MODEL)}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return UI.read_text()


@app.post("/detect")
async def detect(request: Request) -> dict:
    data = parse_multipart(await request.body(), request.headers.get("content-type", ""))
    if data is None:
        raise HTTPException(400, "expected multipart/form-data with an image file")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "could not decode image")
    det = detect_player_nn(image, model_path=CONFIG["model"],
                           conf_threshold=CONFIG["threshold"])
    return detection_to_response(det)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--port", type=int, default=9001)
    args = p.parse_args(argv)
    CONFIG["model"] = args.model
    CONFIG["threshold"] = (args.threshold if args.threshold is not None
                           else load_sidecar_threshold(args.model))
    print(f"model={CONFIG['model']} threshold={CONFIG['threshold']}")
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
