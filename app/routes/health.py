"""健康检查路由。"""
from __future__ import annotations

from fastapi import APIRouter

from ..config import get_settings
from ..runtime import _runner

router = APIRouter()


@router.get("/health")
def health():
    settings = get_settings()
    return {
        "status": "ok",
        "modelLoaded": _runner is not None,
        "device": _runner.device if _runner is not None else settings.device,
        "mock": _runner.mock if _runner is not None else settings.mock_model,
    }
