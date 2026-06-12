# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configs for the native SANA-WM streaming integration."""

from __future__ import annotations

from pathlib import Path

import torch

from flashdreams.infra.encoder.text.gemma import GemmaTextEncoderConfig
from flashdreams.infra.runner import RunnerConfig
from sana_wm.decoder import SanaWMLTXDecoderConfig
from sana_wm.diffusion import SanaWMStage1DiffusionModelConfig
from sana_wm.encoder import SanaWMCameraEncoderConfig
from sana_wm.pipeline import SanaWMStreamingPipelineConfig
from sana_wm.runner import SanaWMStreamingRunnerConfig
from sana_wm.scheduler import SanaWMFlowMatchEulerSchedulerConfig
from sana_wm.transformer import SanaWMStage1TransformerConfig

WM_INFERENCE_ROOT = Path(__file__).resolve().parents[4]
SANA_REPO = WM_INFERENCE_ROOT / "Sana"
SANA_WM_STREAMING_ROOT = WM_INFERENCE_ROOT / "SANA-WM_streaming"

DEFAULT_CONFIG_PATH = SANA_REPO / "configs/sana_wm/sana_wm_streaming_1600m_720p.yaml"
DEFAULT_MODEL_PATH = SANA_WM_STREAMING_ROOT / "sana_dit/model.pt"
DEFAULT_CAUSAL_VAE_PATH = SANA_WM_STREAMING_ROOT / "ltx2_causal_vae"
DEFAULT_REFINER_ROOT = SANA_WM_STREAMING_ROOT / "refiner_diffusers"
DEFAULT_REFINER_GEMMA_ROOT = SANA_WM_STREAMING_ROOT / "gemma3_12b"
DEFAULT_STAGE1_GEMMA_ROOT = WM_INFERENCE_ROOT / "download/SANA-WM_streaming/gemma-2-2b-it"

DEFAULT_DEMO_IMAGE = SANA_REPO / "asset/sana_wm/demo_0.png"
DEFAULT_DEMO_PROMPT = SANA_REPO / "asset/sana_wm/demo_0.txt"
DEFAULT_DEMO_INTRINSICS = SANA_REPO / "asset/sana_wm/demo_0_intrinsics.npy"

SANA_WM_CHI_PROMPT = (
    'Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:',
    "- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.",
    "- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.",
    "Here are examples of how to transform or refine prompts:",
    "- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.",
    "- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.",
    "Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:",
    "User Prompt: ",
)


PIPELINE_SANA_WM_STREAMING_1600M_720P = SanaWMStreamingPipelineConfig(
    name="sana-wm-streaming-1600m-720p",
    enable_sync_and_profile=True,
    fps=16,
    seed=42,
    encoder=SanaWMCameraEncoderConfig(
        sana_repo=SANA_REPO,
        target_height=704,
        target_width=1280,
        vae_stride=(8, 32, 32),
        refiner_block_size=3,
        sink_size=1,
    ),
    decoder=SanaWMLTXDecoderConfig(
        sana_repo=SANA_REPO,
        config_path=DEFAULT_CONFIG_PATH,
        causal_vae_path=DEFAULT_CAUSAL_VAE_PATH,
        refiner_root=DEFAULT_REFINER_ROOT,
        gemma_root=DEFAULT_REFINER_GEMMA_ROOT,
        dtype=torch.bfloat16,
        target_height=704,
        target_width=1280,
        vae_stride=(8, 32, 32),
        sink_size=1,
        block_size=3,
        kv_max_frames=11,
        seed=42,
    ),
    diffusion_model=SanaWMStage1DiffusionModelConfig(
        seed=42,
        transformer=SanaWMStage1TransformerConfig(
            sana_repo=SANA_REPO,
            config_path=DEFAULT_CONFIG_PATH,
            checkpoint_path=DEFAULT_MODEL_PATH,
            dtype=torch.bfloat16,
            target_height=704,
            target_width=1280,
            flow_shift=8.0,
            cfg_scale=1.0,
            num_frame_per_block=3,
            sink_size=1,
            num_cached_blocks=2,
            sink_token=True,
            compile_network=True,
            context_encoder=GemmaTextEncoderConfig(
                model_path=DEFAULT_STAGE1_GEMMA_ROOT,
                model_max_length=300,
                chi_prompt=SANA_WM_CHI_PROMPT,
                dtype=torch.bfloat16,
            ),
        ),
        scheduler=SanaWMFlowMatchEulerSchedulerConfig(
            fixed_timesteps=(1000.0, 960.0, 889.0, 727.0, 0.0),
            base_chunk_frames=3,
            conditioned_prefix_frames=1,
        ),
    ),
)

RUNNER_SANA_WM_STREAMING_1600M_720P = SanaWMStreamingRunnerConfig(
    runner_name=PIPELINE_SANA_WM_STREAMING_1600M_720P.name,
    description="SANA-WM streaming 1.6B 720p camera-control I2V.",
    pipeline=PIPELINE_SANA_WM_STREAMING_1600M_720P,
    image_path=DEFAULT_DEMO_IMAGE,
    prompt_path=DEFAULT_DEMO_PROMPT,
    intrinsics_path=DEFAULT_DEMO_INTRINSICS,
)

PIPELINE_CONFIGS: dict[str, SanaWMStreamingPipelineConfig] = {
    cfg.name: cfg for cfg in (PIPELINE_SANA_WM_STREAMING_1600M_720P,)
}

RUNNER_CONFIGS: dict[str, RunnerConfig] = {
    cfg.runner_name: cfg for cfg in (RUNNER_SANA_WM_STREAMING_1600M_720P,)
}
