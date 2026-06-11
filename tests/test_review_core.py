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
    """Point review_core at a throwaway training_set/ dir. As in production,
    ROTATED is the same dir: rotated copies live beside the originals."""
    d = tmp_path / "training_set"
    d.mkdir()
    monkeypatch.setattr(rc, "SRC", d)
    monkeypatch.setattr(rc, "DROPPED", d / "dropped")
    monkeypatch.setattr(rc, "POSTPONED", tmp_path / "sources_postponed")
    monkeypatch.setattr(rc, "ROTATED", d)
    monkeypatch.setattr(rc, "CACHE", tmp_path / "cache.json")
    return d


def _write_png(src, stem, with_player=True):
    img = blank_minimap()
    if with_player:
        draw_player(img, (200, 150), angle_deg=0)
    cv2.imwrite(str(src / f"{stem}.png"), img)


def _write_sidecar(src, stem, **player):
    source = player.pop("source", "vision")
    p = {"present": True, "x": 1, "y": 2, "angle_deg": None, "confidence": 0.5}
    p.update(player)
    src.joinpath(f"{stem}.json").write_text(json.dumps(
        {"image": f"{stem}.png", "player": p, "source": source}))


# ------------------------------------------------------------------ uncertainty
def test_absent_detection_is_maximally_uncertain():
    assert rc.uncertainty_score(None) == 1.0
    assert rc.uncertainty_score({"present": False}) == 1.0


def test_uncertainty_is_inverse_confidence():
    assert rc.uncertainty_score({"present": True, "confidence": 0.9}) == pytest.approx(0.1)


# ------------------------------------------------------------------ status
def test_status_classification(src):
    assert rc.status_of("a", None) == "pending"
    assert rc.status_of("a", {"source": "vision"}) == "pending"
    assert rc.status_of("a", {"source": "human"}) == "approved"
    assert rc.status_of("a", {"source": "dropped"}) == "dropped"


# ------------------------------------------------------------------ queue order
def test_queue_orders_pending_first_then_done(src):
    _write_png(src, "sure")                              # detector finds it -> low uncertainty
    _write_png(src, "empty", with_player=False)          # abstain -> uncertainty 1.0 -> top
    _write_png(src, "done")
    _write_sidecar(src, "done", source="human")          # approved -> sinks below pending

    q = rc.build_queue({})

    stems = [it["stem"] for it in q]
    assert stems[0] == "empty"                           # most uncertain pending on top
    assert stems[-1] == "done"                           # approved sinks to the bottom
    assert {it["stem"]: it["status"] for it in q}["done"] == "approved"


def test_queue_surfaces_dropped_images(src):
    _write_png(src, "live")
    (src / "dropped").mkdir()
    _write_png(src / "dropped", "gone", with_player=False)

    q = rc.build_queue({})

    by = {it["stem"]: it for it in q}
    assert by["gone"]["status"] == "dropped"
    assert by["live"]["status"] == "pending"


def test_postponed_sink_below_pending(src):
    _write_png(src, "empty", with_player=False)          # pending, uncertainty 1.0
    _write_png(src, "later", with_player=False)          # also 1.0 but postponed
    rc.postpone("later")

    q = rc.build_queue({})

    assert [it["stem"] for it in q] == ["empty", "later"]
    assert {it["stem"]: it["status"] for it in q}["later"] == "postponed"


# ------------------------------------------------------------------ postpone
def test_postpone_moves_png_and_sidecar_out_of_sources(src, tmp_path):
    _write_png(src, "later")
    _write_sidecar(src, "later")

    rc.postpone("later")

    assert not (src / "later.png").exists()
    assert not (src / "later.json").exists()
    assert (tmp_path / "sources_postponed" / "later.png").exists()
    assert (tmp_path / "sources_postponed" / "later.json").exists()


def test_save_label_restores_postponed_image_to_sources(src, tmp_path):
    _write_png(src, "back")
    rc.postpone("back")

    rc.save_label("back", {"present": True, "x": 210, "y": 160,
                           "angle_deg": 90.0, "confidence": 1.0}, {})

    assert (src / "back.png").exists()
    assert not (tmp_path / "sources_postponed" / "back.png").exists()
    assert json.loads((src / "back.json").read_text())["source"] == "human"


def test_drop_works_on_postponed_image(src, tmp_path):
    _write_png(src, "junk")
    rc.postpone("junk")

    rc.drop_image("junk", {"junk": {"width": 467, "height": 467, "marker_px": 14.5}})

    assert not (tmp_path / "sources_postponed" / "junk.png").exists()
    assert (src / "dropped" / "junk.png").exists()


# ------------------------------------------------------------------ rotations
def _write_rotated(stem, rot, json_text="auto"):
    """Drop a <rot>-<stem>.png (content irrelevant) and optional sidecar."""
    rc.ROTATED.mkdir(exist_ok=True)
    (rc.ROTATED / f"{rot}-{stem}.png").write_bytes(b"")
    if json_text == "auto":
        json_text = json.dumps({"rotation_deg": rot})
    if json_text is not None:
        (rc.ROTATED / f"{rot}-{stem}.json").write_text(json_text)


def test_rotations_of_returns_all_three(src):
    for rot in (90, 180, 270):
        _write_rotated("img", rot)

    out = rc.rotations_of("img")

    assert [(r["rot"], r["stem"]) for r in out] == \
        [(90, "90-img"), (180, "180-img"), (270, "270-img")]
    assert all(r["sidecar"]["rotation_deg"] == r["rot"] for r in out)


def test_rotations_of_skips_missing_rotations(src):
    _write_rotated("img", 180)

    assert [r["rot"] for r in rc.rotations_of("img")] == [180]


def test_rotations_of_empty_when_none_exist(src):
    assert rc.rotations_of("img") == []


def test_rotations_of_corrupt_or_missing_sidecar_is_none(src):
    _write_rotated("img", 90, json_text="{not json")
    _write_rotated("img", 180, json_text=None)

    out = rc.rotations_of("img")

    assert [(r["rot"], r["sidecar"]) for r in out] == [(90, None), (180, None)]


def test_rotated_copies_stay_out_of_the_queue(src):
    """Rotated copies live beside originals in the training set but are derived
    data: only the original is a queue item; its rotations stay linked."""
    _write_png(src, "img")
    for rot in (90, 180, 270):
        _write_rotated("img", rot)

    assert rc.list_stems() == ["img"]
    assert [stem for stem, _ in rc._all_records()] == ["img"]
    assert [it["stem"] for it in rc.build_queue({})] == ["img"]


# ------------------------------------------------------------------ write/drop
def test_save_label_writes_human_sidecar(src):
    _write_png(src, "img")

    rc.save_label("img", {"present": True, "x": 210, "y": 160,
                          "angle_deg": 90.0, "confidence": 1.0}, {})

    saved = json.loads((src / "img.json").read_text())
    assert saved["source"] == "human"
    assert saved["player"] == {"present": True, "x": 210, "y": 160,
                               "angle_deg": 90.0, "confidence": 1.0}


def test_drop_moves_png_and_records_absent(src):
    _write_png(src, "junk")

    rc.drop_image("junk", {"junk": {"width": 467, "height": 467, "marker_px": 14.5}})

    assert not (src / "junk.png").exists()
    assert (src / "dropped" / "junk.png").exists()
    dropped = json.loads((src / "dropped" / "junk.json").read_text())
    assert dropped["source"] == "dropped"
    assert dropped["player"]["present"] is False
