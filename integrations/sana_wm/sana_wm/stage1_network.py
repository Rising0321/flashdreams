# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FlashDreams-owned Stage-1 network boundary for SANA-WM."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from sana_wm.kv_cache import SanaKVChunk
from sana_wm.stage1_graph import (
    checkpoint_passthrough_scope,
    precomputed_raymats_scope,
)


class SanaWMStage1DiTNetwork(torch.nn.Module):
    """Thin network module around SANA-WM's cam-control DiT.

    The block implementation still comes from the SANA checkpoint architecture,
    but compile/CUDA-graph wrapping now targets a FlashDreams-owned
    ``nn.Module`` boundary instead of a free helper method on the transformer.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        latent_model_input: Tensor,
        timestep_tensor_model: Tensor,
        prompt_embeds: Tensor,
        *,
        start_f: int,
        end_f: int | None,
        frame_index: Tensor | None,
        kv_cache: SanaKVChunk,
        mask: Tensor,
        data_info: dict[str, Any],
        camera_conditions: Tensor,
        cam_absmap: Tensor,
        cam_raymats: Tensor,
        chunk_plucker: Tensor,
        chunk_index: list[int],
        save_kv_cache: bool = False,
    ) -> Tensor | tuple[Tensor, SanaKVChunk]:
        with (
            checkpoint_passthrough_scope(),
            precomputed_raymats_scope(cam_raymats),
        ):
            result = self.model(
                latent_model_input,
                timestep_tensor_model,
                prompt_embeds,
                start_f=start_f,
                end_f=end_f,
                frame_index=frame_index,
                save_kv_cache=save_kv_cache,
                kv_cache=kv_cache,
                mask=mask,
                data_info=data_info,
                camera_conditions=camera_conditions,
                raymats=cam_raymats,
                cam_pos_embeds={"absmap": cam_absmap},
                chunk_plucker=chunk_plucker,
                chunk_index=chunk_index,
            )

        if save_kv_cache:
            noise_pred, updated_kv_cache = result
            return self._unwrap_sample(noise_pred), updated_kv_cache

        noise_pred, _ = result
        return self._unwrap_sample(noise_pred)

    @staticmethod
    def _unwrap_sample(value: Any) -> Tensor:
        if hasattr(value, "sample"):
            value = value.sample
        return value
