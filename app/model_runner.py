"""SAM2 视频传播 Runner：真实 PyTorch 实现 + 本地 Mock 实现。"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from .config import BASE_DIR, Settings
from .mask_io import (
    decode_mask_base64,
    download_frames_to_jpeg_dir,
    encode_mask_base64,
    parse_color_rgb,
)
from .schemas import (
    FrameItem,
    PromptMask,
    PropagatedFrameMask,
    PropagatedFrameResult,
)


class BaseSam2Runner:
    mock: bool = False
    device: str = "cpu"

    def propagate(
        self, frames: List[FrameItem], prompts: List[PromptMask]
    ) -> List[PropagatedFrameResult]:
        raise NotImplementedError


class MockSam2Runner(BaseSam2Runner):
    """本地无 GPU 联调用占位实现：将首帧 mask 传播到后续帧。"""

    def __init__(self) -> None:
        self.mock = True
        self.device = "cpu"

    def propagate(
        self, frames: List[FrameItem], prompts: List[PromptMask]
    ) -> List[PropagatedFrameResult]:
        decoded: List[Tuple[PromptMask, np.ndarray, Tuple[int, int, int]]] = []
        for p in prompts:
            binary, detected_rgb = decode_mask_base64(p.mask_base64)
            rgb = parse_color_rgb(p.color, detected_rgb)
            decoded.append((p, binary, rgb))

        results: List[PropagatedFrameResult] = []
        for idx in range(1, len(frames)):
            frame_masks: List[PropagatedFrameMask] = []
            for p, binary, rgb in decoded:
                frame_masks.append(
                    PropagatedFrameMask(
                        obj_id=p.obj_id,
                        annotation_id=p.annotation_id,
                        category_en=p.category_en,
                        mask_base64=encode_mask_base64(binary, rgb),
                    )
                )
            results.append(
                PropagatedFrameResult(
                    file_id=frames[idx].file_id,
                    frame_index=idx,
                    masks=frame_masks,
                )
            )
        return results


class RealSam2Runner(BaseSam2Runner):
    """基于官方 facebookresearch/sam2 的 SAM2VideoPredictor 实现。"""

    def __init__(self, settings: Settings) -> None:
        import torch
        from sam2.build_sam import build_sam2_video_predictor

        self.settings = settings
        self.mock = False
        req_dev = (settings.device or "auto").lower()
        if req_dev == "cuda" and torch.cuda.is_available():
            self.device = "cuda"
        elif req_dev in ("mps", "auto") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        elif req_dev == "auto" and torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"
        if not settings.checkpoint_path.exists():
            raise FileNotFoundError(
                f"SAM2 权重文件不存在: {settings.checkpoint_path}，请先下载权重或设置 SAM2_MOCK=1"
            )
        self.predictor = self._build_predictor(
            settings.model_cfg,
            settings.checkpoint_path,
            self.device,
            build_sam2_video_predictor,
        )

    @staticmethod
    def _resolve_local_cfg(model_cfg: str) -> Path | None:
        cfg_path = Path(model_cfg)
        if cfg_path.is_file():
            return cfg_path.resolve()
        rel_path = BASE_DIR / model_cfg
        if rel_path.is_file():
            return rel_path.resolve()
        return None

    @classmethod
    def _build_predictor(cls, model_cfg: str, checkpoint_path: Path, device: str, build_fn):
        local_cfg = cls._resolve_local_cfg(model_cfg)
        if local_cfg is not None:
            from hydra import initialize_config_dir
            from hydra.core.global_hydra import GlobalHydra

            GlobalHydra.instance().clear()
            with initialize_config_dir(
                config_dir=str(local_cfg.parent), version_base="1.2"
            ):
                return build_fn(
                    local_cfg.name,
                    str(checkpoint_path),
                    device=device,
                )
        return build_fn(
            model_cfg,
            str(checkpoint_path),
            device=device,
        )

    def propagate(
        self, frames: List[FrameItem], prompts: List[PromptMask]
    ) -> List[PropagatedFrameResult]:
        import torch

        decoded_colors: Dict[int, Tuple[PromptMask, Tuple[int, int, int]]] = {}
        with tempfile.TemporaryDirectory(prefix="sam2_prop_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            img_w, img_h = download_frames_to_jpeg_dir(
                [f.image_url for f in frames],
                tmp_dir,
                timeout=self.settings.download_timeout_seconds,
            )

            autocast_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device == "cuda"
                else torch.no_grad()
            )
            with torch.inference_mode(), autocast_ctx:
                state = self.predictor.init_state(video_path=str(tmp_dir))
                for p in prompts:
                    binary, detected_rgb = decode_mask_base64(p.mask_base64)
                    if binary.shape != (img_h, img_w):
                        resized = Image.fromarray(binary.astype(np.uint8) * 255).resize(
                            (img_w, img_h), Image.NEAREST
                        )
                        binary = np.array(resized) > 0
                    rgb = parse_color_rgb(p.color, detected_rgb)
                    decoded_colors[p.obj_id] = (p, rgb)
                    self.predictor.add_new_mask(
                        inference_state=state,
                        frame_idx=0,
                        obj_id=p.obj_id,
                        mask=binary,
                    )

                results: List[PropagatedFrameResult] = []
                for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(
                    state
                ):
                    if out_frame_idx == 0:
                        continue
                    frame_masks: List[PropagatedFrameMask] = []
                    for i, obj_id in enumerate(out_obj_ids):
                        mask_bool = (out_mask_logits[i] > 0.0).cpu().numpy().squeeze()
                        if not np.any(mask_bool):
                            continue
                        p, rgb = decoded_colors[int(obj_id)]
                        frame_masks.append(
                            PropagatedFrameMask(
                                obj_id=int(obj_id),
                                annotation_id=p.annotation_id,
                                category_en=p.category_en,
                                mask_base64=encode_mask_base64(mask_bool, rgb),
                            )
                        )
                    results.append(
                        PropagatedFrameResult(
                            file_id=frames[out_frame_idx].file_id,
                            frame_index=out_frame_idx,
                            masks=frame_masks,
                        )
                    )
                self.predictor.reset_state(state)
                return results
