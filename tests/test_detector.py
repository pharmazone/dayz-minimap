import numpy as np

from dayz_minimap.detector import detect_player, find_candidates
from synthetic import (
    blank_minimap, draw_player, draw_waypoint, draw_poi, draw_text,
)


def test_locates_lone_player_disc():
    img = blank_minimap()
    draw_player(img, (300, 180), angle_deg=0)

    det = detect_player(img)

    assert det is not None and det.present
    assert abs(det.x - 300) <= 4
    assert abs(det.y - 180) <= 4


def test_prefers_player_disc_over_waypoint_ring():
    img = blank_minimap()
    draw_waypoint(img, (120, 120), tail_angle_deg=40)   # hollow ring + tail decoy
    draw_player(img, (330, 300), angle_deg=90)

    det = detect_player(img)

    assert det is not None and det.present
    assert abs(det.x - 330) <= 4
    assert abs(det.y - 300) <= 4


def test_returns_none_on_blank_minimap():
    assert detect_player(blank_minimap()) is None


def test_abstains_when_only_waypoints_present():
    img = blank_minimap()
    draw_waypoint(img, (150, 150), tail_angle_deg=20)
    draw_waypoint(img, (320, 260), tail_angle_deg=200)

    assert detect_player(img) is None


def test_ignores_white_poi_and_text():
    img = blank_minimap()
    draw_poi(img, (140, 320))
    draw_text(img, (60, 400), "Lobel")
    draw_player(img, (300, 150), angle_deg=210)

    det = detect_player(img)

    assert det is not None and det.present
    assert abs(det.x - 300) <= 4
    assert abs(det.y - 150) <= 4
