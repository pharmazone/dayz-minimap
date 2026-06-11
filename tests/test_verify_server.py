"""Pure-function tests for tools/verify_server.py (no TestClient — httpx absent)."""
import json

import pytest

import verify_server as vs
from dayz_minimap.detector import Detection


def test_load_sidecar_threshold_reads_json_next_to_model(tmp_path):
    model = tmp_path / "m.onnx"
    (tmp_path / "m.json").write_text(
        json.dumps({"conf_threshold": 0.016736, "input_size": 448, "model": "heatmap"})
    )
    assert vs.load_sidecar_threshold(model) == pytest.approx(0.016736)


def test_load_sidecar_threshold_falls_back_when_missing(tmp_path):
    assert vs.load_sidecar_threshold(tmp_path / "missing.onnx", fallback=0.25) == 0.25


@pytest.mark.parametrize(
    "angle,bearing", [(270.0, 0.0), (0.0, 90.0), (45.0, 135.0), (315.0, 45.0)]
)
def test_detection_to_response_converts_image_angle_to_bearing(angle, bearing):
    det = Detection(True, 120, 240, angle, 0.91, 800, 600)
    assert vs.detection_to_response(det) == {
        "present": True,
        "x": 120,
        "y": 240,
        "angle_image_deg": angle,
        "bearing_deg": bearing,
        "confidence": 0.91,
        "width": 800,
        "height": 600,
    }


def test_detection_to_response_maps_abstain_to_present_false():
    assert vs.detection_to_response(None) == {"present": False}


def _multipart(boundary: str, parts: list[tuple[str, bytes]]) -> bytes:
    body = b""
    for head, payload in parts:
        body += f"--{boundary}\r\n{head}\r\n\r\n".encode() + payload + b"\r\n"
    return body + f"--{boundary}--\r\n".encode()


def test_parse_multipart_extracts_file_payload():
    payload = b"\x89PNG\r\n\x1a\nfake-bytes"
    body = _multipart(
        "----xyz",
        [(
            'Content-Disposition: form-data; name="file"; filename="a.png"\r\n'
            "Content-Type: image/png",
            payload,
        )],
    )
    assert vs.parse_multipart(body, "multipart/form-data; boundary=----xyz") == payload


def test_parse_multipart_skips_plain_fields():
    body = _multipart(
        "BB",
        [
            ('Content-Disposition: form-data; name="note"', b"hello"),
            (
                'Content-Disposition: form-data; name="file"; filename="b.png"',
                b"imagebytes",
            ),
        ],
    )
    assert vs.parse_multipart(body, "multipart/form-data; boundary=BB") == b"imagebytes"


def test_parse_multipart_rejects_non_multipart():
    assert vs.parse_multipart(b"raw bytes", "image/png") is None
