# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graph-safe helpers for the SANA-WM stage-1 upstream network."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils import checkpoint as torch_checkpoint

_STAGE1_PRECOMPUTED_RAYMATS: ContextVar[Tensor | None] = ContextVar(
    "sana_wm_stage1_precomputed_raymats",
    default=None,
)


def install_stage1_graph_hooks() -> None:
    """Patch upstream fused camera prep to accept staged ray matrices.

    SANA-WM's streaming DiT computes UCPE camera ray matrices inside several
    attention paths. The raw helper uses masked in-place writes that are illegal
    during CUDA graph capture. FlashDreams precomputes the ray matrices outside
    graph capture and exposes them here through a context variable, because the
    upstream block forward currently filters the ``raymats`` kwarg before it
    reaches the fused camera GDN branch.
    """
    from diffusion.model.nets.sana_camctrl_blocks import (  # noqa: PLC0415
        _prepare_ray_apply_fns,
    )
    from diffusion.model.ops import fused_streaming  # noqa: PLC0415
    from diffusion.model.ops.fused_cam_gdn import (  # noqa: PLC0415
        _invert_SE3,
        _prepare_ucpe_rope_tables,
        _process_camera_conditions_raymats_only,
        cam_prep_func,
    )

    if getattr(
        fused_streaming._cam_prep_triton,
        "_flashdreams_accepts_precomputed_raymats",
        False,
    ):
        return

    def _cam_prep_triton_graph_safe(
        layer: Any,
        x: Tensor,
        HW: tuple[int, int, int],
        camera_conditions: Tensor,
        rotary_emb: Tensor | None,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Any]:
        if layer.conv_q_cam is not None or layer.conv_v_cam is not None:
            raise NotImplementedError(
                "Triton cam-prep requires k_conv_only=True on the camera branch "
                "(conv_q_cam / conv_v_cam must be None)."
            )

        B, N, _ = x.shape
        T, H_sp, W_sp = HW
        S = H_sp * W_sp
        H_heads = layer.cam_heads
        D_head = layer.cam_head_dim

        qkv_w = torch.cat(
            [
                layer.q_proj_cam.weight,
                layer.k_proj_cam.weight,
                layer.v_proj_cam.weight,
            ]
        )
        qkv_b = torch.cat(
            [
                layer.q_proj_cam.bias,
                layer.k_proj_cam.bias,
                layer.v_proj_cam.bias,
            ]
        )
        qkv_cam = F.linear(x, qkv_w, qkv_b)
        q_raw, k_raw, v_raw = qkv_cam.chunk(3, dim=-1)

        if layer.conv_k_cam is not None:
            k_raw = layer._apply_temporal_short_conv(
                k_raw,
                layer.conv_k_cam,
                HW,
                **kwargs,
            )

        q_raw = q_raw.contiguous().view(B, N, H_heads, D_head).contiguous()
        k_raw = k_raw.contiguous().view(B, N, H_heads, D_head).contiguous()
        v_raw = v_raw.contiguous().view(B, N, H_heads, D_head).contiguous()

        raymats = kwargs.get("raymats")
        if not isinstance(raymats, torch.Tensor):
            raymats = _STAGE1_PRECOMPUTED_RAYMATS.get()
        if not isinstance(raymats, torch.Tensor):
            raymats = _process_camera_conditions_raymats_only(
                camera_conditions,
                B,
                HW,
                layer.patch_size,
            )
        raymats = raymats.reshape(B, -1, 4, 4)
        P = raymats
        P_T = P.transpose(-1, -2).contiguous()
        P_inv = _invert_SE3(P).contiguous()

        if rotary_emb is not None:
            head_dim = D_head
            orig_t_size = head_dim // 2 - 2 * (head_dim // 6)
            orig_h_size = head_dim // 6
            new_head_dim = head_dim // 2
            new_t_size = new_head_dim // 2 - 2 * (new_head_dim // 6)
            new_h_size = new_head_dim // 6
            new_w_size = new_head_dim // 6
            t_part = rotary_emb[..., :new_t_size]
            h_part = rotary_emb[..., orig_t_size : orig_t_size + new_h_size]
            w_part = rotary_emb[
                ...,
                orig_t_size + orig_h_size : orig_t_size + orig_h_size + new_w_size,
            ]
            rotary_emb_cam = torch.cat([t_part, h_part, w_part], dim=-1)
            rotary_emb_cam = fused_streaming._slice_rope_to_current_chunk(
                rotary_emb_cam,
                N,
            )
            rope_cos, rope_sin = _prepare_ucpe_rope_tables(
                rotary_emb_cam,
                N,
                D_head // 2,
                x.device,
            )
        else:
            rotary_emb_cam = None
            rope_cos = torch.ones(
                N,
                D_head // 2,
                device=x.device,
                dtype=torch.float32,
            )
            rope_sin = torch.zeros(
                N,
                D_head // 2,
                device=x.device,
                dtype=torch.float32,
            )

        q_norm_w = layer.q_norm_cam.weight.float().contiguous()
        k_norm_w = layer.k_norm_cam.weight.float().contiguous()
        k_scale = (D_head**-0.5) * (S**-0.5)
        norm_eps_val = float(
            getattr(
                layer.q_norm_cam,
                "eps",
                getattr(layer.q_norm_cam, "variance_epsilon", 1e-6),
            )
        )
        q_cam_trans, k_cam_trans, v_cam_trans, inflation_sq = cam_prep_func(
            q_raw,
            k_raw,
            v_raw,
            q_norm_weight=q_norm_w,
            k_norm_weight=k_norm_w,
            proj_q=P_T,
            proj_kv=P_inv,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            k_scale=k_scale,
            norm_eps=norm_eps_val,
        )
        inflation_sq = inflation_sq.view(B, H_heads, 1, N)

        _, _, apply_fn_o = _prepare_ray_apply_fns(
            head_dim=D_head,
            P=P,
            P_T=P_T,
            P_inv=P_inv,
            rotary_emb=rotary_emb_cam,
        )
        return q_cam_trans, k_cam_trans, v_cam_trans, inflation_sq, apply_fn_o

    _cam_prep_triton_graph_safe._flashdreams_accepts_precomputed_raymats = True
    fused_streaming._cam_prep_triton = _cam_prep_triton_graph_safe


def checkpoint_passthrough(function: Any, *args: Any, **kwargs: Any) -> Any:
    """Inference-only replacement for upstream checkpoint wrappers."""
    for key in (
        "use_reentrant",
        "preserve_rng_state",
        "context_fn",
        "determinism_check",
        "debug",
    ):
        kwargs.pop(key, None)
    return function(*args, **kwargs)


@contextmanager
def checkpoint_passthrough_scope():
    """Disable upstream activation checkpointing within one inference call."""
    original = torch_checkpoint.checkpoint
    torch_checkpoint.checkpoint = checkpoint_passthrough
    try:
        yield
    finally:
        torch_checkpoint.checkpoint = original


@contextmanager
def precomputed_raymats_scope(raymats: Tensor):
    """Expose staged ray matrices to upstream paths that drop the kwarg."""
    token = _STAGE1_PRECOMPUTED_RAYMATS.set(raymats)
    try:
        yield
    finally:
        _STAGE1_PRECOMPUTED_RAYMATS.reset(token)
