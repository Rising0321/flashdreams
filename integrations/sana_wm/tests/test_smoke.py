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

from pathlib import Path
from typing import cast

import pytest
import tomli as tomllib

from flashdreams.infra.runner import RunnerConfig
from flashdreams.infra.diffusion.model import DiffusionModel
from sana_wm import config as config_mod
from sana_wm.config import RUNNER_CONFIGS
from sana_wm.decoder import SanaWMLTXDecoderConfig
from sana_wm.diffusion import SanaWMStage1DiffusionModelConfig
from sana_wm.encoder import SanaWMCameraEncoderConfig
from sana_wm.pipeline import SanaWMStreamingPipelineConfig
from sana_wm.scheduler import SanaWMFlowMatchEulerSchedulerConfig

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


def test_stage1_uses_standard_diffusion_model_lifecycle() -> None:
    cfg = config_mod.PIPELINE_SANA_WM_STREAMING_1600M_720P.diffusion_model
    assert cfg._target is DiffusionModel
    assert isinstance(cfg.scheduler, SanaWMFlowMatchEulerSchedulerConfig)
    assert cfg.scheduler.fixed_timesteps == (1000.0, 960.0, 889.0, 727.0, 0.0)
    assert cfg.scheduler.base_chunk_frames == 3
    assert cfg.scheduler.conditioned_prefix_frames == 1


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
