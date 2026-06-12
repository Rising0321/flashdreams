# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local import helpers for the NVlabs/Sana checkout used by this integration."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}


def apply_sana_wm_fast_defaults() -> None:
    """Apply upstream's numerically-neutral runtime tuning without imports.

    Importing ``inference_sana_wm_streaming`` just to call its helper runs
    that module's top-level allocator setup, including ``expandable_segments``.
    Keep the equivalent tuning local so FlashDreams controls graph-sensitive
    allocator knobs explicitly.
    """
    import torch  # noqa: PLC0415

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(True)

    import torch._inductor.config as inductor_config  # noqa: PLC0415

    inductor_config.coordinate_descent_tuning = True
    inductor_config.epilogue_fusion = True


def import_sana_wm(sana_repo: Path) -> ModuleType:
    """Import SANA-WM's inference module with its required pre-import env."""
    os.environ.setdefault("DISABLE_XFORMERS", "1")
    if _env_flag("SANA_WM_ENABLE_EXPANDABLE_SEGMENTS"):
        os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    repo = sana_repo.expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"SANA repo not found: {repo}")
    repo_str = str(repo)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from inference_video_scripts.wm import inference_sana_wm as upstream

    return upstream


def parse_inference_config(*, sana_repo: Path, config_path: Path) -> Any:
    """Parse a SANA-WM YAML into upstream's ``InferenceConfig``."""
    upstream = import_sana_wm(sana_repo)
    import pyrallis  # noqa: PLC0415

    path = config_path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"SANA-WM config not found: {path}")
    return pyrallis.parse(
        config_class=upstream.InferenceConfig,
        config_path=str(path),
        args=[],
    )
