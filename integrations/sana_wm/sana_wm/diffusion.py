# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SANA-WM stage-1 diffusion-model config."""

from __future__ import annotations

from dataclasses import dataclass, field

from flashdreams.infra.diffusion.model import DiffusionModelConfig
from sana_wm.scheduler import SanaWMFlowMatchEulerSchedulerConfig
from sana_wm.transformer import SanaWMStage1TransformerConfig


@dataclass(kw_only=True)
class SanaWMStage1DiffusionModelConfig(DiffusionModelConfig):
    """Config for SANA-WM stage-1 under the standard FlashDreams loop.

    The target is inherited from :class:`DiffusionModelConfig`: SANA-WM's
    model-specific work lives in ``SanaWMStage1Transformer`` hooks, while the
    denoising loop, final-state handoff, and cache finalization stay in infra.
    """

    transformer: SanaWMStage1TransformerConfig
    scheduler: SanaWMFlowMatchEulerSchedulerConfig = field(
        default_factory=SanaWMFlowMatchEulerSchedulerConfig
    )
