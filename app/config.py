"""SAM2 视频传播推理服务配置，支持通过环境变量覆盖。"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(key: str, default: int) -> int:
    val = os.getenv(key)
    if val is None:
        return default
    try:
        return int(val)
    except ValueError:
        return default


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    def __init__(self) -> None:
        self.checkpoint_path: Path = Path(
            os.getenv("SAM2_CHECKPOINT", str(BASE_DIR / "weights" / "sam2.1_hiera_base_plus.pt"))
        )
        self.model_cfg: str = os.getenv(
            "SAM2_MODEL_CFG", str(BASE_DIR / "weights" / "sam2.1_hiera_b+.yaml")
        )
        self.device: str = os.getenv("SAM2_DEVICE", "cuda")
        self.eager_load_model: bool = _env_bool("SAM2_EAGER_LOAD", False)
        self.mock_model: bool = _env_bool("SAM2_MOCK", False)
        self.download_timeout_seconds: int = _env_int("SAM2_DOWNLOAD_TIMEOUT", 60)
        self.max_frames_per_request: int = _env_int("SAM2_MAX_FRAMES", 200)
        self.cors_origins: list[str] = [
            o.strip() for o in os.getenv("SAM2_CORS_ORIGINS", "*").split(",") if o.strip()
        ]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
