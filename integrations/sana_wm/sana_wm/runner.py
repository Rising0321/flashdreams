# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM streaming runner."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from loguru import logger
from PIL import Image

from flashdreams.infra.runner import Runner, RunnerConfig
from sana_wm.encoder import SanaWMCameraInput
from sana_wm.pipeline import SanaWMStreamingPipeline, SanaWMStreamingPipelineConfig
from sana_wm.upstream import import_sana_wm

DEFAULT_DENOISING_STEP_LIST = "1000,960,889,727,0"
DEFAULT_REFINER_KV_MAX_FRAMES = 11


@dataclass(kw_only=True)
class SanaWMStreamingRunnerConfig(RunnerConfig):
    """Runner config for SANA-WM streaming."""

    _target: type["SanaWMStreamingRunner"] = field(
        default_factory=lambda: SanaWMStreamingRunner
    )

    pipeline: SanaWMStreamingPipelineConfig
    image_path: Path
    prompt_path: Path | None = None
    prompt: str = ""
    camera_path: Path | None = None
    action: str | None = "w-24"
    intrinsics_path: Path | None = None
    num_frames: int = 25
    fps: int = 16
    negative_prompt: str = ""
    translation_speed: float = 0.025
    rotation_speed_deg: float = 0.6
    output_name: str = "sana_wm_streaming"


class SanaWMStreamingRunner(
    Runner[SanaWMStreamingRunnerConfig, SanaWMStreamingPipeline]
):
    """Offline driver that exercises the native FlashDreams SANA-WM pipeline."""

    config: SanaWMStreamingRunnerConfig
    pipeline: SanaWMStreamingPipeline

    def _resolve_prompt(self) -> str:
        if self.config.prompt:
            return self.config.prompt.strip()
        assert self.config.prompt_path is not None, "either --prompt or --prompt-path is required"
        prompt = self.config.prompt_path.read_text(encoding="utf-8", errors="replace").strip()
        assert prompt, f"prompt file is empty: {self.config.prompt_path}"
        return prompt

    def _resolve_camera(self, upstream) -> np.ndarray:
        if self.config.camera_path is not None:
            c2w = np.load(self.config.camera_path).astype(np.float32)
            if c2w.ndim != 3 or c2w.shape[1:] != (4, 4):
                raise ValueError(f"camera_path must be [T,4,4], got {c2w.shape}")
            return c2w
        assert self.config.action is not None, "either --camera-path or --action is required"
        return upstream.action_string_to_c2w(
            self.config.action,
            translation_speed=float(self.config.translation_speed),
            rotation_speed_deg=float(self.config.rotation_speed_deg),
        )

    def run(self) -> None:
        cfg = self.config
        upstream = import_sana_wm(cfg.pipeline.encoder.sana_repo)  # type: ignore[attr-defined]
        image = Image.open(cfg.image_path).convert("RGB")
        prompt = self._resolve_prompt()
        c2w_full = self._resolve_camera(upstream)

        block_pixel = self.pipeline.get_num_output_frames(0)
        requested = min(int(cfg.num_frames), int(c2w_full.shape[0]))
        num_frames = upstream._snap_num_frames(
            requested,
            stride=int(block_pixel),
            upper_bound=int(c2w_full.shape[0]),
        )
        if num_frames != requested:
            logger.warning(
                f"num_frames must be {block_pixel}k+1; requested={requested}, snapped={num_frames}"
            )
        total_blocks = (int(num_frames) - 1) // int(block_pixel)
        if total_blocks <= 0:
            raise ValueError("num_frames is too short for one SANA-WM streaming block.")

        cropped, src_size, resized_size, crop_offset = upstream.resize_and_center_crop(image)
        if cfg.intrinsics_path is not None:
            intr_src = upstream.load_intrinsics(cfg.intrinsics_path, num_frames)
        else:
            intr_one = upstream.estimate_intrinsics_with_pi3x(
                image,
                self.pipeline.device,
                logger,
            )
            intr_src = np.broadcast_to(intr_one, (num_frames, 4)).copy()
        intrinsics = upstream.transform_intrinsics_for_crop(
            intr_src,
            src_size,
            resized_size,
            crop_offset,
        )
        c2w = c2w_full[:num_frames]

        first_frame = _first_frame_tensor(cropped, device=self.pipeline.device)
        cache = self.pipeline.initialize_cache(
            text=[prompt],
            image=first_frame,
            negative_text=cfg.negative_prompt,
            fps=int(cfg.fps),
            n_active_frames=total_blocks * int(self.pipeline.sana_decoder.config.block_size),
        )

        chunks: list[torch.Tensor] = []
        stats_history: list[dict[str, float]] = []
        cam_start = 0
        for ar_idx in range(total_blocks):
            n_input = self.pipeline.get_num_input_frames(ar_idx)
            cam_end = cam_start + n_input
            if cam_end > num_frames:
                break
            camera_input = SanaWMCameraInput(
                poses=torch.from_numpy(c2w[cam_start:cam_end]).to(
                    device=self.pipeline.device,
                    dtype=torch.float32,
                ),
                intrinsics=torch.from_numpy(intrinsics[cam_start:cam_end]).to(
                    device=self.pipeline.device,
                    dtype=torch.float32,
                ),
            )
            if self.is_rank_zero:
                logger.info(
                    f"[{cfg.runner_name}] AR {ar_idx}/{total_blocks}, "
                    f"camera_frames=[{cam_start},{cam_end})"
                )
            video_chunk = self.pipeline.generate(ar_idx, cache, input=camera_input)
            stats = self.pipeline.finalize(ar_idx, cache)
            if stats is not None:
                stats_history.append({"autoregressive_index": ar_idx, **stats})
            chunks.append(video_chunk.detach().cpu())
            cam_start = cam_end

        if not self.is_rank_zero:
            return
        if not chunks:
            raise RuntimeError("No SANA-WM chunks were generated.")

        video = torch.cat(chunks, dim=0)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        video_path = cfg.output_dir / f"{cfg.output_name}.mp4"
        _write_video(rearrange(video, "t c h w -> t h w c"), video_path, fps=cfg.fps)
        logger.info(f"[{cfg.runner_name}] wrote {tuple(video.shape)} -> {video_path.resolve()}")

        if stats_history:
            stats_path = cfg.output_dir / f"stats_{cfg.output_name}.json"
            stats_path.write_text(json.dumps(stats_history, indent=2))
            logger.info(f"[{cfg.runner_name}] wrote stats -> {stats_path.resolve()}")


def _first_frame_tensor(image: Image.Image, *, device: torch.device) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    tensor = torch.from_numpy(arr).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
    return rearrange(tensor, "h w c -> 1 c h w").contiguous()


def _write_video(canvas: torch.Tensor, path: Path, *, fps: int) -> None:
    arr = (canvas.float().numpy() + 1.0) / 2.0
    arr = (arr * 255).clip(0, 255).astype("uint8")
    try:
        import mediapy as media  # noqa: PLC0415

        media.write_video(str(path), arr, fps=fps)
        return
    except (ImportError, RuntimeError):
        pass

    try:
        import cv2  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            "Writing SANA-WM output needs mediapy+ffmpeg or opencv-python."
        ) from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = arr.shape[1:3]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV failed to open video writer for {path}.")
    try:
        for frame in arr:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
