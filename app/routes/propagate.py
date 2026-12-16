"""SAM2 视频传播路由。"""
from __future__ import annotations

import time
from fastapi import APIRouter, HTTPException

from ..config import get_settings
from ..runtime import get_runner
from ..schemas import PropagateRequest, PropagateResponse

router = APIRouter()


@router.post("/propagate", response_model=PropagateResponse)
def propagate(req: PropagateRequest) -> PropagateResponse:
    settings = get_settings()
    if len(req.frames) > settings.max_frames_per_request:
        raise HTTPException(
            status_code=400,
            detail=f"单次请求帧数 {len(req.frames)} 超过上限 {settings.max_frames_per_request}，请分批调用",
        )
    t0 = time.perf_counter()
    try:
        runner = get_runner()
        frame_results = runner.propagate(req.frames, req.prompts)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SAM2 传播失败: {exc}") from exc
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return PropagateResponse(
        frames=frame_results,
        device=runner.device,
        mock=runner.mock,
        elapsed_ms=elapsed_ms,
    )
