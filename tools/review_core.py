"""Core logic for the HITL label-review tool: queue building, uncertainty
ranking, and sidecar read/write/drop. Kept free of any web framework so it can
be unit-tested directly; `review_server.py` wraps these in FastAPI endpoints.

Paths are module globals so tests can point them at a temp directory.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2

from dayz_minimap.detector import detect_player, expected_marker_px

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "dataset"                         # the live dataset: originals + rotated copies
DROPPED = SRC / "dropped"
POSTPONED = ROOT / "sources_postponed"         # postponed images live here, outside the dataset
ROTATED = SRC                                  # augmented copies <rot>-<stem>.png/.json live beside originals
CACHE = ROOT / "tools" / "review_cache.json"   # auto-detection cache (slow to recompute)

# Rotated copies are derived data: they are linked to their original in the UI
# (rotations_of) but never appear in the queue as items of their own.
_ROT_PREFIXES = ("90-", "180-", "270-")


def _is_rotated(stem: str) -> bool:
    return stem.startswith(_ROT_PREFIXES)


# ---------------------------------------------------------------- json helpers
def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data))


def read_sidecar(stem: str) -> dict | None:
    return _load_json(SRC / f"{stem}.json", None)


def rotations_of(stem: str) -> list[dict]:
    """The rotated copies of `stem` that exist in ROTATED (beside the originals
    in the training set). Each entry carries its parsed sidecar (None if
    missing/corrupt)."""
    out = []
    for rot in (90, 180, 270):
        rstem = f"{rot}-{stem}"
        if (ROTATED / f"{rstem}.png").exists():
            out.append({"rot": rot, "stem": rstem,
                        "sidecar": _load_json(ROTATED / f"{rstem}.json", None)})
    return out


# --------------------------------------------------------------- auto-detection
def _detect_uncached(stem: str, base: Path | None = None) -> dict:
    """Run the detector on one image; return a plain dict (also records w/h).
    `base` defaults to SRC (resolved at call time so tests can monkeypatch it)."""
    base = base or SRC
    img = cv2.imread(str(base / f"{stem}.png"))
    if img is None:
        return {"present": False, "x": None, "y": None, "confidence": 0.0,
                "width": 0, "height": 0, "marker_px": 0.0, "unreadable": True}
    h, w = img.shape[:2]
    mpx = round(float(expected_marker_px(img)), 1)
    det = detect_player(img)
    if det is None:
        return {"present": False, "x": None, "y": None, "confidence": 0.0,
                "width": w, "height": h, "marker_px": mpx}
    return {"present": True, "x": det.x, "y": det.y, "confidence": det.confidence,
            "width": w, "height": h, "marker_px": mpx}


def auto_detect(stem: str, cache: dict, base: Path | None = None) -> dict:
    """Cached detector result for `stem`; fills `cache` in place on a miss."""
    if stem not in cache:
        cache[stem] = _detect_uncached(stem, base)
    return cache[stem]


# ------------------------------------------------------------------ queue logic
def list_stems() -> list[str]:
    """Top-level original PNG stems in SRC (dropped/ subdir and derived
    rotated copies are excluded)."""
    return sorted(p.stem for p in SRC.glob("*.png") if not _is_rotated(p.stem))


def status_of(stem: str, sidecar: dict | None) -> str:
    if sidecar is not None and sidecar.get("source") == "dropped":
        return "dropped"
    if sidecar is not None and sidecar.get("source") == "human":
        return "approved"
    return "pending"   # no sidecar, or an unverified vision/manual suggestion


def uncertainty_score(detection: dict | None) -> float:
    """Higher = needs human attention more. An abstain/absent detection is the
    most uncertain (1.0); otherwise 1 - confidence."""
    if not detection or not detection.get("present"):
        return 1.0
    return round(1.0 - float(detection.get("confidence", 0.0)), 4)


_STATUS_RANK = {"pending": 0, "postponed": 1, "approved": 2, "dropped": 3}


def _all_records() -> list[tuple[str, Path]]:
    """(stem, base_dir) for every reviewable image: live originals in SRC,
    dropped ones in SRC/dropped/, postponed ones in sources_postponed/. The
    top-level glob is non-recursive so the three don't mix; rotated copies are
    derived data and stay out of the queue."""
    recs = [(p.stem, SRC) for p in sorted(SRC.glob("*.png")) if not _is_rotated(p.stem)]
    for extra in (DROPPED, POSTPONED):
        if extra.exists():
            recs += [(p.stem, extra) for p in sorted(extra.glob("*.png"))]
    return recs


def build_queue(cache: dict) -> list[dict]:
    """Build the full queue across all statuses (the frontend filters by tab),
    most-uncertain pending items first; reviewed/postponed/dropped sink below."""
    items = []
    for stem, base in _all_records():
        sidecar = _load_json(base / f"{stem}.json", None)
        if base == DROPPED:
            status = "dropped"
        elif base == POSTPONED:
            status = "postponed"
        else:
            status = status_of(stem, sidecar)
        auto = auto_detect(stem, cache, base)
        current = _current_detection(sidecar, auto)
        items.append({
            "stem": stem,
            "status": status,
            "source": (sidecar or {}).get("source", "auto"),
            "uncertainty": uncertainty_score(current),
            "current": current,
            "auto": {k: auto.get(k) for k in ("present", "x", "y", "confidence")},
            "width": auto.get("width"),
            "height": auto.get("height"),
            "marker_px": auto.get("marker_px"),
            "sidecar": sidecar,                      # full existing metadata, for the UI
        })
    items.sort(key=lambda it: (_STATUS_RANK[it["status"]], -it["uncertainty"], it["stem"]))
    return items


def _current_detection(sidecar: dict | None, auto: dict) -> dict:
    """The marker shown in column 2 to start: an existing label if present,
    otherwise the detector's own guess (which never has an angle)."""
    if sidecar is not None:
        p = sidecar.get("player", {})
        return {"present": bool(p.get("present")), "x": p.get("x"), "y": p.get("y"),
                "angle_deg": p.get("angle_deg"), "confidence": float(p.get("confidence", 0.0))}
    return {"present": bool(auto.get("present")), "x": auto.get("x"), "y": auto.get("y"),
            "angle_deg": None, "confidence": float(auto.get("confidence", 0.0))}


# --------------------------------------------------------------- write actions
def build_label(stem: str, payload: dict, auto: dict) -> dict:
    """Assemble a human-sourced sidecar dict from an editor payload."""
    present = bool(payload.get("present", True))
    return {
        "image": f"{stem}.png",
        "width": auto.get("width"),
        "height": auto.get("height"),
        "marker_px": auto.get("marker_px"),
        "player": {
            "present": present,
            "x": int(payload["x"]) if present and payload.get("x") is not None else None,
            "y": int(payload["y"]) if present and payload.get("y") is not None else None,
            "angle_deg": (round(float(payload["angle_deg"]), 1)
                          if present and payload.get("angle_deg") is not None else None),
            "confidence": round(float(payload.get("confidence", 1.0)), 3),
        },
        "source": "human",
        "needs_review": False,
        "note": payload.get("note", ""),
    }


def save_label(stem: str, payload: dict, cache: dict) -> dict:
    _restore_postponed(stem)
    sidecar = build_label(stem, payload, auto_detect(stem, cache))
    _save_json(SRC / f"{stem}.json", sidecar)
    return sidecar


def drop_image(stem: str, cache: dict) -> dict:
    """Move the PNG into sources/dropped/ and record a present=false sidecar
    beside it. Non-destructive: nothing is deleted, the move is reversible."""
    _restore_postponed(stem)
    DROPPED.mkdir(exist_ok=True)
    png = SRC / f"{stem}.png"
    if png.exists():
        shutil.move(str(png), str(DROPPED / f"{stem}.png"))
    auto = cache.get(stem, {})
    sidecar = {
        "image": f"{stem}.png", "width": auto.get("width"), "height": auto.get("height"),
        "marker_px": auto.get("marker_px"),
        "player": {"present": False, "x": None, "y": None, "angle_deg": None, "confidence": 0.0},
        "source": "dropped", "needs_review": False, "note": "dropped from dataset by human",
    }
    _save_json(DROPPED / f"{stem}.json", sidecar)
    # remove any stale sidecar left in sources/
    (SRC / f"{stem}.json").unlink(missing_ok=True)
    return sidecar


def postpone(stem: str) -> None:
    """Move the PNG (and any sidecar) out of sources/ into sources_postponed/.
    The directory itself is the postpone state; reversible like dropping."""
    POSTPONED.mkdir(exist_ok=True)
    _move_pair(stem, SRC, POSTPONED)


def _restore_postponed(stem: str) -> None:
    """If `stem` was postponed, bring its files back into sources/ so the
    normal approve/drop path applies."""
    _move_pair(stem, POSTPONED, SRC)


def _move_pair(stem: str, src_dir: Path, dst_dir: Path) -> None:
    for ext in ("png", "json"):
        f = src_dir / f"{stem}.{ext}"
        if f.exists():
            shutil.move(str(f), str(dst_dir / f.name))


# ---------------------------------------------------------------- persistence
def load_cache() -> dict:
    return _load_json(CACHE, {})


def save_cache(cache: dict) -> None:
    _save_json(CACHE, cache)
