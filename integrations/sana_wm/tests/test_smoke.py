# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cheap import-time checks for the ``sana_wm`` plugin."""

from __future__ import annotations

import os
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import cast

import pytest
import torch
import tomli as tomllib

from flashdreams.infra.diffusion.model import DiffusionModel
from flashdreams.infra.encoder.text.gemma import GemmaTextEncoderConfig
from flashdreams.infra.runner import RunnerConfig
from sana_wm import config as config_mod
from sana_wm.config import RUNNER_CONFIGS
from sana_wm.decoder import SanaWMLTXDecoder, SanaWMLTXDecoderConfig
from sana_wm.diffusion import SanaWMStage1DiffusionModelConfig
from sana_wm.encoder import SanaWMCameraEncoderConfig
from sana_wm.pipeline import SanaWMStreamingPipeline, SanaWMStreamingPipelineConfig
from sana_wm.scheduler import SanaWMFlowMatchEulerSchedulerConfig
from sana_wm.stage1_graph import checkpoint_passthrough, checkpoint_passthrough_scope
import sana_wm.transformer as transformer_mod
from sana_wm.transformer import (
    SanaWMStage1Transformer,
    SanaWMStage1TransformerCache,
    SanaWMStage1TransformerConfig,
)
from sana_wm.upstream import import_sana_wm

pytestmark = pytest.mark.ci_cpu

ENTRY_POINT_GROUP = "flashdreams.runner_configs"


def test_runners_dict_is_non_empty() -> None:
    assert RUNNER_CONFIGS, "RUNNER_CONFIGS is empty"


def test_runner_name_mirrors_pipeline_name() -> None:
    drifted = {
        slug: (cfg.runner_name, cfg.pipeline.name)
        for slug, cfg in RUNNER_CONFIGS.items()
        if cfg.runner_name != cfg.pipeline.name
    }
    assert not drifted, f"runner_name != pipeline.name: {drifted}"


def test_pipeline_config_uses_flashdreams_infra_slots() -> None:
    cfg = config_mod.PIPELINE_SANA_WM_STREAMING_1600M_720P
    assert isinstance(cfg, SanaWMStreamingPipelineConfig)
    assert isinstance(cfg.encoder, SanaWMCameraEncoderConfig)
    assert isinstance(cfg.diffusion_model, SanaWMStage1DiffusionModelConfig)
    assert isinstance(cfg.decoder, SanaWMLTXDecoderConfig)
    assert isinstance(cfg.diffusion_model.transformer, SanaWMStage1TransformerConfig)
    assert isinstance(
        cfg.diffusion_model.transformer.context_encoder,
        GemmaTextEncoderConfig,
    )
    assert not hasattr(cfg.diffusion_model.transformer, "text_encoder")
    assert cfg.diffusion_model.transformer.use_cuda_graph is True
    assert cfg.diffusion_model.transformer.compile_network is True
    assert cfg.diffusion_model.transformer.compile_network_mode == "default"
    assert cfg.diffusion_model.transformer.requires_negative_context_embeddings is False
    assert cfg.diffusion_model.transformer.cuda_graph_warmup_iters == 2
    assert cfg.decoder.compile_refiner is True
    assert cfg.decoder.compile_refiner_mode == "max-autotune-no-cudagraphs"
    assert cfg.decoder.compile_refiner_dynamic is True
    assert cfg.decoder.use_refiner_cuda_graph is True
    assert cfg.decoder.refiner_cuda_graph_warmup_iters == 2


def test_stage1_uses_standard_diffusion_model_lifecycle() -> None:
    cfg = config_mod.PIPELINE_SANA_WM_STREAMING_1600M_720P.diffusion_model
    assert cfg._target is DiffusionModel
    assert isinstance(cfg.scheduler, SanaWMFlowMatchEulerSchedulerConfig)
    assert cfg.scheduler.fixed_timesteps == (1000.0, 960.0, 889.0, 727.0, 0.0)
    assert cfg.scheduler.base_chunk_frames == 3
    assert cfg.scheduler.conditioned_prefix_frames == 1


def test_pipeline_oneshot_encoder_lifecycle_delegates_to_transformer() -> None:
    calls: list[str] = []

    class FakeTransformer:
        def ensure_context_encoder_loaded(self) -> None:
            calls.append("ensure")

        def release_oneshot_encoders(self) -> None:
            calls.append("release")

    pipeline = SanaWMStreamingPipeline.__new__(SanaWMStreamingPipeline)
    pipeline.diffusion_model = SimpleNamespace(transformer=FakeTransformer())

    pipeline._ensure_oneshot_encoders_loaded()
    pipeline.release_oneshot_encoders()

    assert calls == ["ensure", "release"]


def test_entry_points_match_module_literals() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject.open("rb") as fh:
        meta = tomllib.load(fh)
    entries = meta["project"]["entry-points"][ENTRY_POINT_GROUP]
    assert set(entries) == set(RUNNER_CONFIGS)

    for slug, target in entries.items():
        module_name, attr = target.split(":", 1)
        assert module_name == "sana_wm.config"
        cfg = cast(RunnerConfig, getattr(config_mod, attr))
        assert cfg.runner_name == slug


def test_decoder_compiles_refiner_transformer_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, str, bool]] = []

    def fake_compile(module: object, *, mode: str, dynamic: bool) -> object:
        calls.append((module, mode, dynamic))
        return f"compiled:{module}"

    monkeypatch.setattr(torch, "compile", fake_compile)

    cfg = SanaWMLTXDecoderConfig(
        sana_repo=Path("/unused/sana"),
        config_path=Path("/unused/config.yaml"),
        causal_vae_path=Path("/unused/vae"),
        refiner_root=Path("/unused/refiner"),
        gemma_root=Path("/unused/gemma"),
        compile_refiner=True,
        compile_refiner_mode="default",
        compile_refiner_dynamic=False,
    )
    decoder = SanaWMLTXDecoder.__new__(SanaWMLTXDecoder)
    torch.nn.Module.__init__(decoder)
    decoder.config = cfg
    decoder.refiner = SimpleNamespace(transformer="raw-transformer")
    decoder._refiner_transformer_compiled = False

    decoder._compile_refiner_transformer_once()
    decoder._compile_refiner_transformer_once()

    assert calls == [("raw-transformer", "default", False)]
    assert decoder.refiner.transformer == "compiled:raw-transformer"


def test_stage1_cuda_graph_capture_boundary_waits_for_stable_window() -> None:
    sink_cfg = SanaWMStage1TransformerConfig(
        sana_repo=Path("/unused/sana"),
        config_path=Path("/unused/config.yaml"),
        checkpoint_path=Path("/unused/model.pt"),
        context_encoder=GemmaTextEncoderConfig(model_path=Path("/unused/gemma")),
        num_cached_blocks=2,
        sink_token=True,
    )
    no_sink_cfg = SanaWMStage1TransformerConfig(
        sana_repo=Path("/unused/sana"),
        config_path=Path("/unused/config.yaml"),
        checkpoint_path=Path("/unused/model.pt"),
        context_encoder=GemmaTextEncoderConfig(model_path=Path("/unused/gemma")),
        num_cached_blocks=2,
        sink_token=False,
    )

    transformer = SanaWMStage1Transformer.__new__(SanaWMStage1Transformer)
    transformer.config = sink_cfg
    assert transformer._compute_cuda_graph_capture_ar_idx() == 2

    transformer.config = no_sink_cfg
    assert transformer._compute_cuda_graph_capture_ar_idx() == 3


def test_stage1_selects_drain_before_steady_graph_replay() -> None:
    calls: list[str] = []

    class FakeWrapper:
        def drain(self) -> None:
            calls.append("drain")

        def __call__(self) -> None:
            calls.append("graph")

    transformer = SanaWMStage1Transformer.__new__(SanaWMStage1Transformer)
    transformer._predict_model = lambda: calls.append("eager")
    transformer._model_call = FakeWrapper()
    transformer._cuda_graph_capture_ar_idx = 2

    transformer._select_model_call(SimpleNamespace(current_ar_index=1))()
    transformer._select_model_call(SimpleNamespace(current_ar_index=2))()

    assert calls == ["drain", "graph"]


def test_stage1_rebuilds_cuda_graph_wrapper_per_rollout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wrappers: list[object] = []

    class FakeWrapper:
        def __init__(self, fn: object, warmup_iters: int) -> None:
            self.fn = fn
            self.warmup_iters = warmup_iters
            wrappers.append(self)

    monkeypatch.setattr(transformer_mod, "CUDAGraphWrapper", FakeWrapper)

    transformer = SanaWMStage1Transformer.__new__(SanaWMStage1Transformer)
    transformer.config = SanaWMStage1TransformerConfig(
        sana_repo=Path("/unused/sana"),
        config_path=Path("/unused/config.yaml"),
        checkpoint_path=Path("/unused/model.pt"),
        context_encoder=GemmaTextEncoderConfig(model_path=Path("/unused/gemma")),
        cuda_graph_warmup_iters=7,
    )
    transformer._use_cuda_graph = True
    transformer._predict_model = lambda: None

    transformer._reset_model_call_for_rollout()
    first = transformer._model_call
    transformer._reset_model_call_for_rollout()

    assert len(wrappers) == 2
    assert first is not transformer._model_call
    assert wrappers[0].warmup_iters == 7
    assert wrappers[1].warmup_iters == 7


def test_stage1_graph_denoise_bounds_avoid_dynamic_end_f() -> None:
    transformer = SanaWMStage1Transformer.__new__(SanaWMStage1Transformer)
    transformer._use_cuda_graph = True
    transformer._cuda_graph_capture_ar_idx = 2

    condition = SimpleNamespace(start_f=7, end_f=10)
    cache = SimpleNamespace(
        current_ar_index=2,
        active_frame_index=torch.arange(7, 10),
    )

    assert transformer._denoise_frame_bounds(cache, condition) == (7, None)

    cache.current_ar_index = 1
    assert transformer._denoise_frame_bounds(cache, condition) == (7, 10)

    cache.current_ar_index = 2
    cache.active_frame_index = None
    assert transformer._denoise_frame_bounds(cache, condition) == (7, 10)


def test_stage1_predict_flow_uses_denoise_only_model_call() -> None:
    captured_kwargs: dict[str, object] = {}
    transformer = SanaWMStage1Transformer.__new__(SanaWMStage1Transformer)

    condition = SimpleNamespace(
        start_f=0,
        end_f=3,
        camera_conditions=torch.zeros(1),
        chunk_plucker=torch.zeros(1),
    )
    cache = SimpleNamespace(
        current_ar_index=2,
        cfg_scale=1.0,
        active_start_f=0,
        active_end_f=3,
        active_frame_index=None,
        active_kv_cache=[],
        active_finalize_kv_cache=[],
        model_kwargs_base={"data_info": {}},
        active_local_chunk_index=[0],
    )

    def require_camera_condition(self, input: object, ar_idx: int) -> object:
        del self, input, ar_idx
        return condition

    def prepare_step_cache(self, cache_obj: object, condition_obj: object) -> None:
        del self, cache_obj, condition_obj
        raise AssertionError("predict_flow must not prepare KV cache directly")

    def pin_first_frame(self, noisy_latent: torch.Tensor, *, cache: object) -> None:
        del self, noisy_latent, cache

    def prepare_conditioning_tensors(
        self,
        condition_obj: object,
        *,
        cache: object,
        do_cfg: bool,
        latent_model_input: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        del self, condition_obj, cache, do_cfg, latent_model_input
        return (
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1),
        )

    def model_timesteps(
        self,
        *,
        timestep: torch.Tensor,
        cache: object,
        condition: object,
        batch_size: int,
    ) -> torch.Tensor:
        del self, cache, condition, batch_size
        return timestep.reshape(1)

    def select_model_call(self, cache_obj: object):
        del self, cache_obj

        def call(*args: object, **kwargs: object) -> torch.Tensor:
            del args
            captured_kwargs.update(kwargs)
            return torch.zeros(1, 1, 3, 2, 2)

        return call

    transformer._require_camera_condition = MethodType(require_camera_condition, transformer)
    transformer._prepare_step_cache = MethodType(prepare_step_cache, transformer)
    transformer._pin_conditioned_first_frame_ = MethodType(pin_first_frame, transformer)
    transformer._prepare_conditioning_tensors = MethodType(
        prepare_conditioning_tensors,
        transformer,
    )
    transformer._model_timesteps = MethodType(model_timesteps, transformer)
    transformer._select_model_call = MethodType(select_model_call, transformer)

    out = transformer.predict_flow(
        noisy_latent=torch.ones(1, 1, 3, 2, 2),
        timestep=torch.tensor(1.0),
        cache=cache,
        input=condition,
    )

    assert out.shape == (1, 1, 3, 2, 2)
    assert "save_kv_cache" not in captured_kwargs
    assert "cam_absmap" in captured_kwargs
    assert "cam_raymats" in captured_kwargs


def test_stage1_cache_start_prepares_step_cache() -> None:
    calls: list[tuple[int, int]] = []
    condition = SimpleNamespace(start_f=1, end_f=4)
    cache = SanaWMStage1TransformerCache(
        first_latent=torch.zeros(1, 1, 1, 1, 1),
        text=SimpleNamespace(),
        latent_h=1,
        latent_w=1,
        latent_channels=1,
        kv_cache=SimpleNamespace(),
        kv_cache_manager=SimpleNamespace(),
        chunk_indices=[0],
        flow_shift=8.0,
        cfg_scale=1.0,
        num_frame_per_block=3,
        num_cached_blocks=2,
        sink_token=True,
        model_kwargs_base={"data_info": {}},
    )

    def prepare_step_cache(
        cache_obj: SanaWMStage1TransformerCache,
        condition_obj: object,
    ) -> None:
        calls.append((cache_obj.current_ar_index, condition_obj.end_f))
        cache_obj.active_start_f = condition_obj.start_f
        cache_obj.active_end_f = condition_obj.end_f
        cache_obj.active_kv_cache = []
        cache_obj.active_finalize_kv_cache = []

    cache.prepare_step_cache = prepare_step_cache
    cache.bind_condition(condition)

    cache.start(3)

    assert calls == [(3, 4)]
    assert cache.active_start_f == 1
    assert cache.active_end_f == 4


def test_stage1_checkpoint_passthrough_removes_checkpoint_only_kwargs() -> None:
    captured_kwargs: dict[str, object] = {}

    def fn(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
        captured_kwargs.update(kwargs)
        return x + 1

    out = checkpoint_passthrough(
        fn,
        torch.tensor(1),
        use_reentrant=False,
        preserve_rng_state=True,
        determinism_check="default",
        real_kwarg="kept",
    )

    assert out.item() == 2
    assert captured_kwargs == {"real_kwarg": "kept"}


def test_stage1_checkpoint_passthrough_scope_restores_checkpoint() -> None:
    from torch.utils import checkpoint as torch_checkpoint

    original = torch_checkpoint.checkpoint

    with checkpoint_passthrough_scope():
        assert torch_checkpoint.checkpoint is checkpoint_passthrough

    assert torch_checkpoint.checkpoint is original


def test_import_sana_wm_does_not_enable_expandable_segments_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SANA_WM_ENABLE_EXPANDABLE_SEGMENTS", raising=False)
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    with pytest.raises(FileNotFoundError):
        import_sana_wm(Path("/definitely/missing/sana"))

    assert "PYTORCH_ALLOC_CONF" not in os.environ
    assert "PYTORCH_CUDA_ALLOC_CONF" not in os.environ


def test_import_sana_wm_expandable_segments_is_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SANA_WM_ENABLE_EXPANDABLE_SEGMENTS", "1")
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    with pytest.raises(FileNotFoundError):
        import_sana_wm(Path("/definitely/missing/sana"))

    assert os.environ["PYTORCH_ALLOC_CONF"] == "expandable_segments:True"
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
