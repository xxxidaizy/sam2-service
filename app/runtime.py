"""进程级 Runner 单例。"""
from __future__ import annotations

import threading
from typing import Optional

from .config import get_settings
from .model_runner import BaseSam2Runner, MockSam2Runner, RealSam2Runner

_lock = threading.Lock()
_runner: Optional[BaseSam2Runner] = None


def get_runner() -> BaseSam2Runner:
    global _runner
    if _runner is not None:
        return _runner
    with _lock:
        if _runner is not None:
            return _runner
        settings = get_settings()
        if settings.mock_model:
            _runner = MockSam2Runner()
        else:
            _runner = RealSam2Runner(settings)
        return _runner


def try_eager_load() -> Optional[str]:
    try:
        get_runner()
        return None
    except Exception as exc:
        return str(exc)
