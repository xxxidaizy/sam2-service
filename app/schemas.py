"""请求与响应 Schema。"""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class FrameItem(BaseModel):
    file_id: str = Field(..., description="帧对应的 SubPackageFile ID")
    image_url: str = Field(..., description="可访问的图像 URL 或本地文件路径")


class PromptMask(BaseModel):
    obj_id: int = Field(..., ge=1, description="实例 ID（正整数）")
    annotation_id: str = Field(..., description="前端/后端标注 ID")
    category_en: str = Field(default="", description="标签英文名")
    color: Optional[str] = Field(default=None, description="可选 RGBA/RGB 颜色，如 '255,0,0'")
    mask_base64: str = Field(..., description="首帧 mask（data:image/png;base64,... 或纯 base64）")


class PropagateRequest(BaseModel):
    frames: list[FrameItem] = Field(..., min_length=2, description="帧序列，frames[0] 为首帧，frames[1:] 为待传播帧")
    prompts: list[PromptMask] = Field(..., min_length=1, description="首帧的实例 mask 列表")


class PropagatedFrameMask(BaseModel):
    obj_id: int
    annotation_id: str
    category_en: str
    mask_base64: str


class PropagatedFrameResult(BaseModel):
    file_id: str
    frame_index: int
    masks: list[PropagatedFrameMask]


class PropagateResponse(BaseModel):
    frames: list[PropagatedFrameResult]
    device: str
    mock: bool
    elapsed_ms: int
