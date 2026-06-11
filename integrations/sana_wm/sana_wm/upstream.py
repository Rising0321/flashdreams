# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local import helpers for the NVlabs/Sana checkout used by this integration."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any


def import_sana_wm(sana_repo: Path) -> ModuleType:
    """Import SANA-WM's inference module with its required pre-import env."""
    os.environ.setdefault("DISABLE_XFORMERS", "1")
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
