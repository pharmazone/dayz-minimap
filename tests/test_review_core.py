"""Unit tests for the HITL review core (queue ranking + sidecar actions),
exercised against a temp sources/ dir so nothing real is touched.
"""
import json

import cv2
import numpy as np
import pytest

import review_core as rc
from synthetic import blank_minimap, draw_player


@pytest.fixture
def src(tmp_path, monkeypatch):
    """Point review_core at a throwaway sources/ dir."""
    d = tmp_path / "sources"
    d.mkdir()
    monkeypatch.setattr(rc, "SRC", d)
    monkeypatch.setattr(rc, "DROPPED", d / "dropped")
    monkeypatch.setattr(rc, "CACHE", tmp_path / "cache.json")
    monkeypatch.setattr(rc, "STATE", tmp_path / "state.json")
    return d


def _write_png(src, stem, with_player=True):
    img = blank_minimap()
    if with_player:
        draw_player(img, (200, 150), angle_deg=0)
    cv2.imwrite(str(src / f"{stem}.png"), img)


def _write_sidecar(src, stem, **player):
    p = {"present": True, "x": 1, "y": 2, "angle_deg": None, "confidence": 0.5}
    p.update(player)
    src.joinpath(f"{stem}.json").write_text(json.dumps(
        {"image": f"{stem}.png", "player": p, "source": player.pop("source", "vision")}))


# ------------------------------------------------------------------ uncertainty
def test_absent_detection_is_maximally_uncertain():
    assert rc.uncertainty_score(None) == 1.0
    assert rc.uncertainty_score({"present": False}) == 1.0


def test_uncertainty_is_inverse_confidence():
    assert rc.uncertainty_score({"present": True, "confidence": 0.9}) == pytest.approx(0.1)


# ------------------------------------------------------------------ status
def test_status_classification(src):
    assert rc.status_of("a", None, set()) == "pending"
    assert rc.status_of("a", {"source": "vision"}, set()) == "pending"
    assert rc.status_of("a", None, {"a"}) == "postponed"
    assert rc.status_of("a", {"source": "human"}, set()) == "approved"
    assert rc.status_of("a", {"source": "dropped"}, set()) == "dropped"


# ------------------------------------------------------------------ queue order
def test_queue_orders_pending_first_then_done(src):
    _write_png(src, "sure")                              # detector finds it -> low uncertainty
    _write_png(src, "empty", with_player=False)          # abstain -> uncertainty 1.0 -> top
    _write_png(src, "done")
    _write_sidecar(src, "done", source="human")          # approved -> sinks below pending

    cache, postponed = {}, set()
    q = rc.build_queue(cache, postponed)

    stems = [it["stem"] for it in q]
    assert stems[0] == "empty"                           # most uncertain pending on top
    assert stems[-1] == "done"                           # approved sinks to the bottom
    assert {it["stem"]: it["status"] for it in q}["done"] == "approved"


def test_queue_surfaces_dropped_images(src):
    _write_png(src, "live")
    (src / "dropped").mkdir()
    _write_png(src / "dropped", "gone", with_player=False)

    q = rc.build_queue({}, set())

    by = {it["stem"]: it for it in q}
    assert by["gone"]["status"] == "dropped"
    assert by["live"]["status"] == "pending"


def test_postponed_sink_below_pending(src):
    _write_png(src, "empty", with_player=False)          # pending, uncertainty 1.0
    _write_png(src, "later", with_player=False)          # also 1.0 but postponed
    cache, postponed = {}, {"later"}

    q = rc.build_queue(cache, postponed)

    assert [it["stem"] for it in q] == ["empty", "later"]


# ------------------------------------------------------------------ write/drop
def test_save_label_writes_human_sidecar(src):
    _write_png(src, "img")
    cache, postponed = {}, {"img"}

    rc.save_label("img", {"present": True, "x": 210, "y": 160,
                          "angle_deg": 90.0, "confidence": 1.0}, cache, postponed)

    saved = json.loads((src / "img.json").read_text())
    assert saved["source"] == "human"
    assert saved["player"] == {"present": True, "x": 210, "y": 160,
                               "angle_deg": 90.0, "confidence": 1.0}
    assert "img" not in postponed                        # approving clears postpone


def test_drop_moves_png_and_records_absent(src):
    _write_png(src, "junk")
    cache, postponed = {"junk": {"width": 467, "height": 467, "marker_px": 14.5}}, set()

    rc.drop_image("junk", cache, postponed)

    assert not (src / "junk.png").exists()
    assert (src / "dropped" / "junk.png").exists()
    dropped = json.loads((src / "dropped" / "junk.json").read_text())
    assert dropped["source"] == "dropped"
    assert dropped["player"]["present"] is False
