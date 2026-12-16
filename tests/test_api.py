"""SAM2 推理服务 Mock 模式冒烟测试。"""
from __future__ import annotations

import base64
import io
import os

os.environ["SAM2_MOCK"] = "1"

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _make_mask_b64() -> str:
    arr = np.zeros((16, 16, 4), dtype=np.uint8)
    arr[4:12, 4:12] = [255, 0, 0, 255]
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["mock"] is True


def test_propagate_mock():
    payload = {
        "frames": [
            {"file_id": "f0", "image_url": "http://example.com/0.jpg"},
            {"file_id": "f1", "image_url": "http://example.com/1.jpg"},
            {"file_id": "f2", "image_url": "http://example.com/2.jpg"},
        ],
        "prompts": [
            {
                "obj_id": 1,
                "annotation_id": "anno_1",
                "category_en": "flat.stair_step",
                "color": "255,0,0",
                "mask_base64": _make_mask_b64(),
            }
        ],
    }
    resp = client.post("/propagate", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["mock"] is True
    assert len(body["frames"]) == 2
    assert body["frames"][0]["file_id"] == "f1"
    assert body["frames"][0]["masks"][0]["mask_base64"].startswith("data:image/png;base64,")
