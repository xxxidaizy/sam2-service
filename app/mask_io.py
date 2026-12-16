"""Mask 编解码与帧图像下载工具。"""
from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import requests
from PIL import Image


def decode_mask_base64(mask_b64: str) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """解码 PNG base64 为二值 bool mask (H, W)，同时提取原图主色 (R, G, B)。"""
    raw = mask_b64.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    img_bytes = base64.b64decode(raw)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]
    rgb_sum = arr[:, :, :3].sum(axis=2)
    # 兼容透明底彩色 mask 和黑底白前景 mask
    if np.any(alpha < 255):
        binary = alpha > 0
    else:
        binary = rgb_sum > 0

    color = (0, 180, 255)
    if np.any(binary):
        fg_pixels = arr[binary][:, :3]
        non_black = fg_pixels[fg_pixels.sum(axis=1) > 0]
        if len(non_black) > 0:
            r, g, b = np.median(non_black, axis=0).astype(int)
            color = (int(r), int(g), int(b))
    return binary, color


def parse_color_rgb(color_str: Optional[str], fallback: Tuple[int, int, int]) -> Tuple[int, int, int]:
    if not color_str:
        return fallback
    cleaned = color_str.strip().replace("rgba(", "").replace("rgb(", "").replace(")", "")
    parts = [p.strip() for p in cleaned.split(",")]
    if len(parts) >= 3:
        try:
            return (int(float(parts[0])), int(float(parts[1])), int(float(parts[2])))
        except ValueError:
            pass
    return fallback


def encode_mask_base64(binary_mask: np.ndarray, rgb: Tuple[int, int, int]) -> str:
    """将二值 mask (H, W) 编码为透明底彩色 PNG data URL，与前端 SAM mask 格式一致。"""
    h, w = binary_mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[binary_mask, 0] = rgb[0]
    rgba[binary_mask, 1] = rgb[1]
    rgba[binary_mask, 2] = rgb[2]
    rgba[binary_mask, 3] = 255
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def download_frames_to_jpeg_dir(image_urls: list[str], out_dir: Path, timeout: int = 60) -> Tuple[int, int]:
    """将帧图像下载/读取并保存为 SAM2VideoPredictor 要求的 00000.jpg 序列。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    first_size = (0, 0)
    for idx, url in enumerate(image_urls):
        dst = out_dir / f"{idx:05d}.jpg"
        if url.startswith(("http://", "https://")):
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            img = Image.open(io.BytesIO(resp.content)).convert("RGB")
        else:
            img = Image.open(url).convert("RGB")
        if idx == 0:
            first_size = img.size  # (W, H)
        img.save(dst, format="JPEG", quality=95)
    return first_size
