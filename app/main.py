"""SAM2 视频传播 FastAPI 入口。

启动示例：
  SAM2_MOCK=1 uvicorn app.main:app --host 0.0.0.0 --port 8001
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import get_settings
from .routes import health, propagate
from .runtime import try_eager_load


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.eager_load_model:
        err = try_eager_load()
        if err:
            print(f"[startup] SAM2 模型预加载失败（将懒加载重试）: {err}")
        else:
            print("[startup] SAM2 模型预加载完成")
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="SAM2 视频传播推理服务",
        version="0.1.0",
        description="基于首帧精标 mask 向后续帧传播目标分割结果。",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(propagate.router)
    return app


app = create_app()
