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

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import numpy as np
import pytest
from aiohttp import FormData
from aiohttp.test_utils import TestClient, TestServer

from flashdreams.serving.webrtc.server import SessionBusyError
from sana_wm.webrtc.server import build_runtime_config, create_app
from sana_wm.webrtc.session import (
    SanaWMControlIntegrator,
    SanaWMImagePayload,
    SanaWMKeyboardResampler,
    SanaWMRuntimeConfig,
    SanaWMSessionInput,
    SanaWMWebRTCSessionManager,
    _ManagedSanaWMSession,
    _normalize_control_key,
)

pytestmark = pytest.mark.ci_cpu


class FakeSessionManager:
    def __init__(self) -> None:
        self.answer_payload = {"sdp": "fake-answer-sdp", "type": "answer"}
        self.preload_calls = 0
        self.shutdown_calls = 0
        self.offers: list[tuple[str, str]] = []
        self.pending_inputs: list[SanaWMSessionInput] = []
        self.active = False
        self.runtime_ready = False
        self.raise_busy = False
        self.reset_calls = 0
        self.initial_scene: dict[str, object] = {
            "first_frame_url": "/api/session/first_frame",
            "prompt": "drive through a SANA-WM demo scene",
            "model": "FakeSanaWM",
            "resolution": {"width": 1280, "height": 704},
            "has_first_frame": True,
        }
        self.first_frame = SanaWMImagePayload(
            data=b"fake-first-frame",
            content_type="image/jpeg",
        )

    def has_active_session(self) -> bool:
        return self.active

    def is_runtime_ready(self) -> bool:
        return self.runtime_ready

    def get_initial_scene(self) -> dict[str, object]:
        return self.initial_scene

    def get_first_frame(self) -> SanaWMImagePayload:
        return self.first_frame

    def set_pending_session_input(self, session_input: SanaWMSessionInput) -> None:
        self.pending_inputs.append(session_input)
        self.initial_scene = {
            **self.initial_scene,
            "prompt": session_input.prompt or self.initial_scene["prompt"],
            "input_source": "uploaded",
        }

    async def preload_runtime(self) -> None:
        self.preload_calls += 1
        self.runtime_ready = True

    async def create_answer(self, *, offer_sdp: str, offer_type: str) -> dict[str, str]:
        self.offers.append((offer_sdp, offer_type))
        if self.raise_busy:
            raise SessionBusyError("A SANA-WM session is already active.")
        self.active = True
        return self.answer_payload

    async def reset_session(self) -> dict[str, object]:
        self.reset_calls += 1
        self.active = False
        return self.initial_scene

    async def shutdown(self) -> None:
        self.shutdown_calls += 1
        self.active = False
        self.runtime_ready = False


class RecordingChannel:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def send(self, message: str) -> None:
        self.messages.append(message)


async def _build_client(manager: FakeSessionManager) -> TestClient:
    app = create_app(
        session_manager=manager,
        request_session_url="http://127.0.0.1:8089/request_session",
    )
    server = TestServer(app)
    client = TestClient(server)
    await client.start_server()
    return client


@pytest.mark.asyncio
async def test_request_session_serves_sana_wm_html() -> None:
    manager = FakeSessionManager()
    client = await _build_client(manager)
    try:
        assert manager.preload_calls == 1
        response = await client.get("/request_session")
        body = await response.text()
        assert response.status == 200
        assert "SANA-WM WebRTC Viewer" in body
        assert "Reset Session" in body
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_healthz_reports_runtime_ready() -> None:
    manager = FakeSessionManager()
    client = await _build_client(manager)
    try:
        response = await client.get("/healthz")
        payload = await response.json()
        assert response.status == 200
        assert payload["runtime_ready"] is True
        assert payload["session_active"] is False
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_offer_returns_answer_payload() -> None:
    manager = FakeSessionManager()
    client = await _build_client(manager)
    try:
        response = await client.post(
            "/api/webrtc/offer",
            json={"sdp": "offer-sdp", "type": "offer"},
        )
        payload = await response.json()
        assert response.status == 200
        assert payload == manager.answer_payload
        assert manager.offers == [("offer-sdp", "offer")]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_initial_scene_route_returns_preview_metadata() -> None:
    manager = FakeSessionManager()
    client = await _build_client(manager)
    try:
        response = await client.get("/api/session/initial_scene")
        payload = await response.json()
        assert response.status == 200
        assert payload == manager.initial_scene
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_session_reset_route_reinitializes_rollout() -> None:
    manager = FakeSessionManager()
    manager.active = True
    client = await _build_client(manager)
    try:
        response = await client.post("/api/session/reset")
        payload = await response.json()
        assert response.status == 200
        assert payload == manager.initial_scene
        assert manager.reset_calls == 1
        assert manager.active is False
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_first_frame_route_serves_manager_image() -> None:
    manager = FakeSessionManager()
    client = await _build_client(manager)
    try:
        response = await client.get("/api/session/first_frame")
        body = await response.read()
        assert response.status == 200
        assert response.headers["Content-Type"] == "image/jpeg"
        assert body == b"fake-first-frame"
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_session_input_upload_stores_prompt_and_image() -> None:
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
        "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
    )
    manager = FakeSessionManager()
    client = await _build_client(manager)
    try:
        form = FormData()
        form.add_field("prompt", "fly forward through the demo scene")
        form.add_field(
            "image",
            png_bytes,
            filename="scene.png",
            content_type="image/png",
        )

        response = await client.post("/api/session/input", data=form)
        payload = await response.json()

        assert response.status == 200
        assert payload["prompt"] == "fly forward through the demo scene"
        assert payload["input_source"] == "uploaded"
        assert len(manager.pending_inputs) == 1
        session_input = manager.pending_inputs[0]
        assert session_input.prompt == "fly forward through the demo scene"
        assert session_input.first_frame_image_bytes == png_bytes
        assert session_input.first_frame_content_type == "image/png"
    finally:
        await client.close()


def test_sana_control_key_mapping_keeps_arrows_separate_from_wasd() -> None:
    assert _normalize_control_key("ArrowUp") == "up"
    assert _normalize_control_key("ArrowLeft") == "left"
    assert _normalize_control_key("a") == "a"

    resampler = SanaWMKeyboardResampler(fps=16, start_v=10.0)
    assert resampler.on_edge(arrival_t=10.01, event="keydown", key="w")
    assert resampler.on_edge(arrival_t=10.08, event="keydown", key="ArrowLeft")

    states = resampler.sample_frame_states(2)

    assert states[0] == frozenset({"w"})
    assert states[1] == frozenset({"w", "left"})


def test_sana_control_integrator_maps_wasd_to_motion_and_arrows_to_camera() -> None:
    integrator = SanaWMControlIntegrator(
        translation_speed=0.1,
        rotation_speed_deg=10.0,
        fps=16,
    )
    strafe = integrator.integrate_frame_states([frozenset({"a"})])
    assert strafe[-1, 0, 3] < -0.09
    assert abs(float(strafe[-1, 2, 3])) < 1e-6

    integrator.reset()
    yaw = integrator.integrate_frame_states([frozenset({"right"})])
    assert yaw[-1, 0, 2] > 0.1
    assert np.allclose(yaw[-1, :3, 3], 0.0)


@pytest.mark.asyncio
async def test_datachannel_accepts_continuous_keydown_keyup_events() -> None:
    manager = SanaWMWebRTCSessionManager(
        runtime_config=SanaWMRuntimeConfig(num_frames=25, fps=16)
    )
    channel = RecordingChannel()
    managed_session = _ManagedSanaWMSession(
        runtime=object(),
        video_track=object(),
        peer_connection=object(),
        resampler=SanaWMKeyboardResampler(fps=16, start_v=100.0),
        control_channel=channel,
    )

    await manager._handle_datachannel_message(
        managed_session=managed_session,
        raw_message='{"type":"action","action":{"event":"keydown","key":"w"}}',
    )
    await manager._handle_datachannel_message(
        managed_session=managed_session,
        raw_message='{"type":"action","action":{"event":"keyup","key":"w"}}',
    )
    await manager._handle_datachannel_message(
        managed_session=managed_session,
        raw_message='{"type":"action","action":{"event":"keydown","key":"ArrowRight"}}',
    )

    assert managed_session.first_action_received.is_set()
    assert managed_session.resampler.event_log_size() == 3
    assert len(managed_session.pending_action_arrivals) == 3
    assert channel.messages == []


def test_build_runtime_config_can_disable_refiner_compile() -> None:
    cfg = build_runtime_config(
        argparse.Namespace(
            config_name="sana-wm-streaming-1600m-720p",
            device="cuda:0",
            seed=42,
            image_path=Path("image.png"),
            prompt_path=Path("prompt.txt"),
            intrinsics_path=None,
            num_frames=25,
            fps=16,
            output_dir=Path("outputs"),
            streaming_encoder="libx264",
            streaming_crf=18,
            streaming_preset="ultrafast",
            ice_server=(),
            no_default_ice_servers=True,
            warmup_chunks=0,
            refiner_sigmas="0.909375,0.0",
            denoising_step_list="1000,0",
            skip_refiner=False,
            no_refiner_compile=True,
            no_refiner_cuda_graph=True,
            stage1_cuda_graph=False,
            no_stage1_compile=True,
        )
    )

    assert cfg.compile_refiner is False
    assert cfg.refiner_cuda_graph is False
    assert cfg.stage1_cuda_graph is False
    assert cfg.stage1_compile_network is False
