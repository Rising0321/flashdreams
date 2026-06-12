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

"""SANA-WM WebRTC session runtime.

SANA-WM's public streaming entrypoint consumes a complete camera trajectory per
call. The WebRTC adapter keeps the browser interaction model continuous by
running a per-session generation worker: sparse keydown/keyup events are
resampled into short camera horizons, each horizon is generated through the
upstream streaming pipeline, and decoded chunks are pushed into the WebRTC video
track as soon as SANA emits them.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from aiortc import (
    RTCConfiguration,
    RTCIceServer,
    RTCPeerConnection,
    RTCSessionDescription,
)
from loguru import logger
from PIL import Image

from flashdreams.serving.webrtc.media import BufferedVideoTrack
from flashdreams.serving.webrtc.server import SessionBusyError
from flashdreams.serving.webrtc.warmup import (
    run_loopback_warmup_session,
    wait_for_ice_gathering_complete,
)
from flashdreams.infra.config import derive_config
from sana_wm.config import (
    DEFAULT_DEMO_IMAGE,
    DEFAULT_DEMO_INTRINSICS,
    DEFAULT_DEMO_PROMPT,
    PIPELINE_CONFIGS,
)
from sana_wm.encoder import SanaWMCameraInput
from sana_wm.pipeline import SanaWMStreamingPipeline
from sana_wm.runner import (
    DEFAULT_DENOISING_STEP_LIST,
    DEFAULT_REFINER_KV_MAX_FRAMES,
)
from sana_wm.upstream import apply_sana_wm_fast_defaults, import_sana_wm

MAX_UPLOAD_IMAGE_BYTES = 15 * 1024 * 1024
MAX_REMOTE_IMAGE_BYTES = 15 * 1024 * 1024
REMOTE_READ_TIMEOUT_S = 20.0
DEFAULT_CLIENT_LIVENESS_TIMEOUT_S = 300.0
CLIENT_LIVENESS_CHECK_INTERVAL_S = 1.0
HTTP_AUTO_CONTINUE_IDLE_S = 5.0
"""Stop held-key auto-generation if the HTTP client stops polling this long."""
WEBRTC_CHANNEL_OPEN_TIMEOUT_S = 45.0
DEFAULT_PUBLIC_ICE_SERVER_URLS = (
    "stun:stun.l.google.com:19302",
    "stun:global.stun.twilio.com:3478",
)


class SanaWMRuntimeError(RuntimeError):
    """Raised when the SANA-WM WebRTC runtime is used incorrectly."""


@dataclass(slots=True)
class SanaWMRuntimeConfig:
    """Runtime knobs for one SANA-WM WebRTC server process."""

    config_name: str = "sana-wm-streaming-1600m-720p"
    device: str = "cuda:0"
    seed: int = 42

    image_path: Path = DEFAULT_DEMO_IMAGE
    prompt_path: Path = DEFAULT_DEMO_PROMPT
    intrinsics_path: Path | None = DEFAULT_DEMO_INTRINSICS

    num_frames: int = 721
    fps: int = 16
    cfg_scale: float = 1.0
    flow_shift: float = 8.0
    negative_prompt: str = ""
    denoising_step_list: str = DEFAULT_DENOISING_STEP_LIST
    num_frame_per_block: int = 3
    refiner_block_size: int = 3
    refiner_kv_max_frames: int = DEFAULT_REFINER_KV_MAX_FRAMES
    refiner_sigmas: tuple[float, ...] = (0.909375, 0.725, 0.421875, 0.0)
    """Refiner Euler schedule; fewer steps = lower per-chunk latency."""
    skip_refiner: bool = False
    """Decode stage-1 latents directly through causal VAE for lower latency."""
    compile_refiner: bool = True
    """Compile the refiner transformer before loopback warmup."""
    refiner_cuda_graph: bool = True
    """Capture/replay steady-state refiner predict steps."""
    refiner_seed: int = 42
    sink_size: int = 1
    num_cached_blocks: int = 2
    sink_token: bool = True
    stage1_cuda_graph: bool = True
    """Capture/replay the steady-state Stage-1 denoise subgraph."""

    stage1_compile_network: bool = True
    """Compile the Stage-1 DiT network before CUDA Graph warmup."""

    translation_speed: float = 0.025
    rotation_speed_deg: float = 0.6

    output_dir: Path = Path("outputs/sana_wm_webrtc")
    streaming_crf: int = 18
    streaming_preset: str = "ultrafast"
    streaming_encoder: str = "libx264"

    offload_vae: bool = False
    offload_refiner: bool = False
    offload_text_encoder: bool = False
    ice_server_urls: tuple[str, ...] = DEFAULT_PUBLIC_ICE_SERVER_URLS

    warmup_chunks: int = 3
    """Loopback warmup chunks generated at preload to absorb torch.compile."""

    warmup_timeout_s: float = 600.0


@dataclass(frozen=True, slots=True)
class SanaWMSessionInput:
    """Pending browser-provided prompt and first-frame overrides."""

    prompt: str | None = None
    first_frame_image_bytes: bytes | None = None
    first_frame_image_url: str | None = None
    first_frame_content_type: str = "image/jpeg"


@dataclass(frozen=True, slots=True)
class SanaWMImagePayload:
    """HTTP image payload for the first-frame preview route."""

    data: bytes
    content_type: str


@dataclass(slots=True)
class SanaWMPersistentState:
    """Long-lived SANA streaming state for one WebRTC session."""

    prompt: str
    num_frames: int
    latent_frames: int
    num_chunks: int
    output_frames_per_chunk: int
    c2w_full: np.ndarray
    intrinsics_vec4: np.ndarray
    raymap_tensor: torch.Tensor
    chunk_plucker_tensor: torch.Tensor
    stage1_iter: Any
    z: torch.Tensor
    refiner_runner: Any
    vae_streaming_decoder: Any
    sink_size: int
    block_size: int
    generated_output_frames: int = 0
    next_chunk_index: int = 0
    last_frame: np.ndarray | None = None


def normalize_prompt_text(prompt: str) -> str:
    """Collapse browser prompt whitespace."""

    return " ".join(prompt.split())


def _content_type_for_image_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    if suffix == ".webp":
        return "image/webp"
    return "application/octet-stream"


def _validate_remote_url(url: str, *, field_name: str) -> str:
    normalized = url.strip()
    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"{field_name} must be an http(s) URL.")
    return normalized


def _read_remote_bytes(
    url: str, *, max_bytes: int, field_name: str
) -> tuple[bytes, str]:
    normalized = _validate_remote_url(url, field_name=field_name)
    request = urllib.request.Request(
        normalized,
        headers={"User-Agent": "flashdreams-sana-wm-webrtc/1.0"},
    )
    try:
        with urllib.request.urlopen(
            request, timeout=REMOTE_READ_TIMEOUT_S
        ) as response:
            data = response.read(max_bytes + 1)
            content_type = response.headers.get_content_type()
    except urllib.error.URLError as exc:
        raise ValueError(f"Failed to fetch {field_name}: {exc.reason}") from exc
    if len(data) > max_bytes:
        raise ValueError(f"{field_name} exceeds {max_bytes} bytes.")
    if not data:
        raise ValueError(f"{field_name} returned an empty response.")
    return data, content_type


def _decode_image_bytes(image_bytes: bytes, *, field_name: str) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"{field_name} could not be decoded as an image.") from exc
    return image


def _image_to_jpeg_payload(image: Image.Image) -> SanaWMImagePayload:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return SanaWMImagePayload(data=buffer.getvalue(), content_type="image/jpeg")


def _build_rtc_configuration(ice_server_urls: tuple[str, ...]) -> RTCConfiguration | None:
    urls = [url for url in ice_server_urls if url]
    if not urls:
        return None
    return RTCConfiguration(iceServers=[RTCIceServer(urls=urls)])


def _write_rgb_video(
    frames: np.ndarray,
    path: Path,
    *,
    fps: int,
    encoder: str = "libx264",
    crf: int = 18,
    preset: str = "ultrafast",
) -> str:
    """Encode RGB frames into a browser-playable fragmented H.264 MP4.

    Browsers cannot decode OpenCV's default ``mp4v`` (MPEG-4 Part 2) codec, so
    HTTP fallback chunks are H.264 fMP4 segments that work both as a plain
    ``<video src>`` and as Media Source Extensions appends. Returns the MSE
    MIME string (e.g. ``video/mp4; codecs="avc1.64001F"``).
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected RGB frames [T,H,W,3], got {tuple(frames.shape)}")

    try:
        return _write_rgb_video_with_encoder(
            frames,
            path,
            fps=fps,
            encoder=encoder,
            crf=crf,
            preset=preset,
        )
    except Exception:
        if encoder == "libx264":
            raise
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
        logger.warning(
            "SANA-WM HTTP chunk encoder={} failed; falling back to libx264.",
            encoder,
        )
        return _write_rgb_video_with_encoder(
            frames,
            path,
            fps=fps,
            encoder="libx264",
            crf=crf,
            preset="ultrafast",
        )


def _write_rgb_video_with_encoder(
    frames: np.ndarray,
    path: Path,
    *,
    fps: int,
    encoder: str,
    crf: int,
    preset: str,
) -> str:
    import av  # noqa: PLC0415

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames.shape[1:3]
    container = av.open(
        str(path),
        mode="w",
        format="mp4",
        options={"movflags": "+frag_keyframe+empty_moov+default_base_moof"},
    )
    try:
        stream = container.add_stream(encoder, rate=int(fps))
        stream.width = int(width)
        stream.height = int(height)
        stream.pix_fmt = "yuv420p"
        if "nvenc" in encoder:
            stream.options = {
                "preset": "p1" if preset == "ultrafast" else preset,
                "tune": "ull",
                "rc": "vbr",
                "cq": str(int(crf)),
                "delay": "0",
                "bf": "0",
            }
        else:
            stream.options = {
                "crf": str(int(crf)),
                "preset": preset,
                "tune": "zerolatency",
            }
        for frame in frames:
            video_frame = av.VideoFrame.from_ndarray(
                np.ascontiguousarray(frame), format="rgb24"
            )
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    codec_tag = "avc1.42E01F"
    with av.open(str(path)) as written:
        extradata = written.streams.video[0].codec_context.extradata
        if extradata is not None and len(extradata) >= 4 and extradata[0] == 1:
            # avcC header: [version, profile_idc, profile_compat, level_idc].
            codec_tag = f"avc1.{extradata[1]:02X}{extradata[2]:02X}{extradata[3]:02X}"
    return f'video/mp4; codecs="{codec_tag}"'


def _pil_to_tensor(image: Image.Image, *, device: torch.device) -> torch.Tensor:
    arr = np.asarray(image, dtype=np.float32)
    tensor = torch.from_numpy(arr).to(device=device, dtype=torch.bfloat16) / 127.5 - 1.0
    return tensor.permute(2, 0, 1).unsqueeze(0).contiguous()


SANA_SUPPORTED_CONTROL_KEYS = frozenset(
    {"w", "a", "s", "d", "up", "down", "left", "right"}
)
SANA_KEY_ALIASES = {
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
}
SANA_KEY_TO_CONTROL = {
    "w": "forward",
    "s": "back",
    "a": "strafe_left",
    "d": "strafe_right",
    "left": "yaw_left",
    "right": "yaw_right",
    "up": "pitch_up",
    "down": "pitch_down",
}
SANA_TAU_PRESS = 0.45
SANA_TAU_COAST = 1.0


def _normalize_control_key(key: str) -> str:
    normalized = key.strip().lower()
    return SANA_KEY_ALIASES.get(normalized, normalized)


@dataclass(slots=True)
class _SanaKeyboardState:
    pressed_keys: set[str] = field(default_factory=set)
    _press_order: dict[str, int] = field(default_factory=dict)
    _press_counter: int = 0

    def apply_event(self, *, event: str, key: str) -> bool:
        normalized_key = _normalize_control_key(key)
        if normalized_key not in SANA_SUPPORTED_CONTROL_KEYS:
            return False

        normalized_event = event.strip().lower()
        if normalized_event == "keydown":
            self.pressed_keys.add(normalized_key)
            self._press_counter += 1
            self._press_order[normalized_key] = self._press_counter
            return True
        if normalized_event == "keyup":
            self.pressed_keys.discard(normalized_key)
            self._press_order.pop(normalized_key, None)
            return True
        return False

    def _latest_pressed(self, keys: tuple[str, ...]) -> str | None:
        latest_key: str | None = None
        latest_idx = -1
        for key in keys:
            if key not in self.pressed_keys:
                continue
            idx = self._press_order.get(key, -1)
            if idx >= latest_idx:
                latest_idx = idx
                latest_key = key
        return latest_key

    def resolved_effective_keys(self) -> frozenset[str]:
        effective: set[str] = set()
        for key in (
            self._latest_pressed(("w", "s")),
            self._latest_pressed(("a", "d")),
            self._latest_pressed(("left", "right")),
            self._latest_pressed(("up", "down")),
        ):
            if key is not None:
                effective.add(key)
        return frozenset(effective)


class SanaWMKeyboardResampler:
    """Resample sparse browser key edges into per-frame SANA control states."""

    def __init__(self, *, fps: int, start_v: float = 0.0) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self._fps = int(fps)
        self._dt = 1.0 / float(fps)
        self.next_chunk_start_v = float(start_v)
        self._event_log: deque[tuple[float, dict[str, str]]] = deque()
        self._carried_state = _SanaKeyboardState()

    @property
    def dt(self) -> float:
        return self._dt

    def on_edge(self, *, arrival_t: float, event: str, key: str) -> bool:
        normalized_key = _normalize_control_key(key)
        if normalized_key not in SANA_SUPPORTED_CONTROL_KEYS:
            return False
        normalized_event = event.strip().lower()
        if normalized_event not in {"keydown", "keyup"}:
            return False
        self._event_log.append(
            (float(arrival_t), {"event": normalized_event, "key": normalized_key})
        )
        return True

    def sample_frame_states(self, num_output_frames: int) -> list[frozenset[str]]:
        if num_output_frames < 1:
            raise ValueError("num_output_frames must be >= 1")

        chunk_start_v = self.next_chunk_start_v
        chunk_end_v = chunk_start_v + num_output_frames * self._dt
        while self._event_log and self._event_log[0][0] < chunk_start_v:
            _, payload = self._event_log.popleft()
            self._carried_state.apply_event(**payload)

        states: list[frozenset[str]] = []
        for frame_idx in range(num_output_frames):
            frame_t = chunk_start_v + (frame_idx + 1) * self._dt
            while self._event_log and self._event_log[0][0] <= frame_t:
                _, payload = self._event_log.popleft()
                self._carried_state.apply_event(**payload)
            states.append(self._carried_state.resolved_effective_keys())

        self.next_chunk_start_v = chunk_end_v
        return states

    def reset(self, *, start_v: float) -> None:
        self._event_log.clear()
        self._carried_state = _SanaKeyboardState()
        self.next_chunk_start_v = float(start_v)

    def event_log_size(self) -> int:
        return len(self._event_log)


@dataclass(slots=True)
class _SanaVelocityState:
    tx: float = 0.0
    sx: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0

    def snap_to(self, target: "_SanaVelocityState") -> None:
        self.tx = target.tx
        self.sx = target.sx
        self.yaw = target.yaw
        self.pitch = target.pitch

    def step_toward(self, target: "_SanaVelocityState", dt: float) -> None:
        for attr in ("tx", "sx", "yaw", "pitch"):
            current = float(getattr(self, attr))
            target_value = float(getattr(target, attr))
            tau = SANA_TAU_PRESS if abs(target_value) > 1e-12 else SANA_TAU_COAST
            alpha = 1.0 - math.exp(-dt / tau)
            setattr(self, attr, current + alpha * (target_value - current))


def _rot_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        dtype=np.float64,
    )


def _rot_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(
        [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        dtype=np.float64,
    )


class SanaWMControlIntegrator:
    """Integrate SANA browser controls into OpenCV camera-to-world poses."""

    def __init__(
        self,
        *,
        translation_speed: float,
        rotation_speed_deg: float,
        pitch_limit_deg: float = 60.0,
        fps: int = 16,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.translation_speed = float(translation_speed)
        self.rotation_speed_rad = math.radians(float(rotation_speed_deg))
        self.pitch_limit_rad = math.radians(float(pitch_limit_deg))
        self.dt = 1.0 / float(fps)
        self.pose = np.eye(4, dtype=np.float64)
        self.pitch = 0.0
        self.velocity = _SanaVelocityState()
        self._last_controls: set[str] = set()

    def reset(self, pose: np.ndarray | None = None) -> None:
        if pose is None:
            self.pose = np.eye(4, dtype=np.float64)
            self.pitch = 0.0
        else:
            if pose.shape != (4, 4):
                raise ValueError(f"Expected pose shape (4, 4), got {pose.shape}")
            self.pose = pose.astype(np.float64, copy=True)
            self.pitch = float(np.arctan2(self.pose[2, 1], self.pose[1, 1]))
        self.velocity = _SanaVelocityState()
        self._last_controls.clear()

    def current_pose(self) -> np.ndarray:
        return self.pose.astype(np.float32, copy=True)

    def integrate_frame_states(
        self, frame_states: list[frozenset[str]]
    ) -> np.ndarray:
        poses: list[np.ndarray] = [self.current_pose()]
        for keys in frame_states:
            controls = {
                SANA_KEY_TO_CONTROL[key]
                for key in keys
                if key in SANA_KEY_TO_CONTROL
            }
            target = self._controls_to_target_velocity(controls)
            if controls - self._last_controls:
                self.velocity.snap_to(target)
            else:
                self.velocity.step_toward(target, self.dt)
            self._last_controls = controls
            poses.append(self._step(self.velocity))
        return np.stack(poses, axis=0).astype(np.float32)

    def _controls_to_target_velocity(self, controls: set[str]) -> _SanaVelocityState:
        forward = (1.0 if "forward" in controls else 0.0) - (
            1.0 if "back" in controls else 0.0
        )
        strafe = (1.0 if "strafe_right" in controls else 0.0) - (
            1.0 if "strafe_left" in controls else 0.0
        )
        yaw = (1.0 if "yaw_right" in controls else 0.0) - (
            1.0 if "yaw_left" in controls else 0.0
        )
        pitch = (1.0 if "pitch_up" in controls else 0.0) - (
            1.0 if "pitch_down" in controls else 0.0
        )
        return _SanaVelocityState(
            tx=forward * self.translation_speed,
            sx=strafe * self.translation_speed,
            yaw=yaw * self.rotation_speed_rad,
            pitch=pitch * self.rotation_speed_rad,
        )

    def _step(self, velocity: _SanaVelocityState) -> np.ndarray:
        new_pitch = max(
            -self.pitch_limit_rad,
            min(self.pitch_limit_rad, self.pitch + velocity.pitch),
        )
        pitch_step = new_pitch - self.pitch
        self.pitch = new_pitch

        rotation = self.pose[:3, :3]
        rotation_new = _rot_y(velocity.yaw) @ rotation @ _rot_x(pitch_step)

        forward = rotation_new[:, 2].copy()
        forward[1] = 0.0
        right = rotation_new[:, 0].copy()
        right[1] = 0.0
        forward_norm = float(np.linalg.norm(forward))
        right_norm = float(np.linalg.norm(right))
        if forward_norm > 0:
            forward /= forward_norm + 1e-6
        if right_norm > 0:
            right /= right_norm + 1e-6

        translation = self.pose[:3, 3] + forward * velocity.tx + right * velocity.sx
        self.pose = np.eye(4, dtype=np.float64)
        self.pose[:3, :3] = rotation_new
        self.pose[:3, 3] = translation
        return self.current_pose()


class SanaWMInferenceRuntime:
    """Single-GPU runtime that keeps the native FlashDreams pipeline resident."""

    def __init__(self, config: SanaWMRuntimeConfig | None = None) -> None:
        self.config = config or SanaWMRuntimeConfig()
        self._device: torch.device | None = None
        self._pipeline: SanaWMStreamingPipeline | None = None
        self._cache: Any | None = None
        self._upstream: Any | None = None
        self._closed = False
        self._generation_lock = asyncio.Lock()
        self._current_image: Image.Image | None = None
        self._prompt: str | None = None
        self._intrinsics_vec4: np.ndarray | None = None
        self._ar_index = 0
        self._pose_integrator = SanaWMControlIntegrator(
            translation_speed=self.config.translation_speed,
            rotation_speed_deg=self.config.rotation_speed_deg,
            fps=self.config.fps,
        )

    async def initialize(self) -> None:
        if self._pipeline is not None:
            return
        await asyncio.to_thread(self._initialize_sync)

    async def close(self) -> None:
        self._closed = True
        await asyncio.to_thread(self._close_sync)

    async def reset_for_new_session(
        self, session_input: SanaWMSessionInput | None = None
    ) -> None:
        if self._closed:
            raise SanaWMRuntimeError("Runtime is closed.")
        if self._pipeline is None:
            raise SanaWMRuntimeError("Runtime is not initialized.")
        async with self._generation_lock:
            await asyncio.to_thread(self._reset_for_new_session_sync, session_input)

    def peek_generation_num_frames(self) -> int:
        if self._pipeline is None:
            return max(2, int(self.config.num_frames))
        return self._pipeline.get_num_input_frames(self._ar_index)

    def peek_output_frame_count(self) -> int:
        if self._pipeline is None:
            return max(1, int(self.config.refiner_block_size) * 8)
        return self._pipeline.get_num_output_frames(self._ar_index)

    async def generate_chunk(
        self,
        *,
        frame_states: list[frozenset[str]],
        chunk_index: int,
        video_track: BufferedVideoTrack,
        loop: asyncio.AbstractEventLoop,
        progress_callback: Any | None = None,
    ) -> dict[str, object]:
        if self._closed:
            raise SanaWMRuntimeError("Runtime is closed.")
        if self._pipeline is None:
            raise SanaWMRuntimeError("Runtime is not initialized.")
        async with self._generation_lock:
            return await asyncio.to_thread(
                self._generate_chunk_sync,
                frame_states,
                chunk_index,
                video_track,
                loop,
                progress_callback,
            )

    async def generate_chunk_frames(
        self,
        *,
        frame_states: list[frozenset[str]],
        chunk_index: int,
        progress_callback: Any | None = None,
    ) -> tuple[dict[str, object], np.ndarray]:
        if self._closed:
            raise SanaWMRuntimeError("Runtime is closed.")
        if self._pipeline is None:
            raise SanaWMRuntimeError("Runtime is not initialized.")
        async with self._generation_lock:
            return await asyncio.to_thread(
                self._generate_chunk_payload_sync,
                frame_states,
                chunk_index,
                progress_callback,
            )

    def _initialize_sync(self) -> None:
        if self._pipeline is not None:
            return
        if self.config.config_name not in PIPELINE_CONFIGS:
            supported = ", ".join(sorted(PIPELINE_CONFIGS))
            raise ValueError(
                f"Unknown config_name={self.config.config_name!r}. Supported: {supported}"
            )
        self._device = torch.device(self.config.device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for SANA-WM WebRTC serving.")
        if self._device.type == "cuda":
            torch.cuda.set_device(self._device)

        pipeline_config = PIPELINE_CONFIGS[self.config.config_name]
        self._upstream = import_sana_wm(pipeline_config.encoder.sana_repo)  # type: ignore[attr-defined]
        apply_sana_wm_fast_defaults()
        effective_config = derive_config(
            pipeline_config,
            fps=int(self.config.fps),
            seed=int(self.config.seed),
            negative_prompt=self.config.negative_prompt,
            encoder=dict(
                refiner_block_size=int(self.config.refiner_block_size),
                sink_size=int(self.config.sink_size),
            ),
            decoder=dict(
                block_size=int(self.config.refiner_block_size),
                kv_max_frames=int(self.config.refiner_kv_max_frames),
                sink_size=int(self.config.sink_size),
                seed=int(self.config.refiner_seed),
                sigmas=tuple(float(v) for v in self.config.refiner_sigmas),
                skip_refiner=bool(self.config.skip_refiner),
                compile_refiner=bool(self.config.compile_refiner),
                use_refiner_cuda_graph=bool(self.config.refiner_cuda_graph),
            ),
            diffusion_model=dict(
                seed=int(self.config.seed),
                scheduler=dict(
                    fixed_timesteps=tuple(float(v) for v in self._parse_denoising_steps()),
                    base_chunk_frames=int(self.config.num_frame_per_block),
                    conditioned_prefix_frames=int(self.config.sink_size),
                ),
                transformer=dict(
                    cfg_scale=float(self.config.cfg_scale),
                    flow_shift=float(self.config.flow_shift),
                    num_frame_per_block=int(self.config.num_frame_per_block),
                    sink_size=int(self.config.sink_size),
                    num_cached_blocks=int(self.config.num_cached_blocks),
                    sink_token=bool(self.config.sink_token),
                    compile_network=bool(self.config.stage1_compile_network),
                    use_cuda_graph=bool(self.config.stage1_cuda_graph),
                ),
            ),
        )
        self._pipeline = effective_config.setup().to(device=self._device).eval()

    def _close_sync(self) -> None:
        self._pipeline = None
        self._cache = None
        self._upstream = None
        self._current_image = None
        self._prompt = None
        self._intrinsics_vec4 = None
        self._ar_index = 0
        if self._device is not None and self._device.type == "cuda":
            torch.cuda.synchronize(device=self._device)
            torch.cuda.empty_cache()

    def _load_default_prompt(self) -> str:
        prompt = self.config.prompt_path.read_text(
            encoding="utf-8", errors="replace"
        ).strip()
        return normalize_prompt_text(prompt)

    def _load_default_first_frame(self) -> Image.Image:
        return Image.open(self.config.image_path).convert("RGB")

    def _load_session_first_frame(
        self, session_input: SanaWMSessionInput | None
    ) -> Image.Image:
        if session_input is not None and session_input.first_frame_image_bytes:
            return _decode_image_bytes(
                session_input.first_frame_image_bytes,
                field_name="Uploaded first-frame image",
            )
        if session_input is not None and session_input.first_frame_image_url:
            image_bytes, _ = _read_remote_bytes(
                session_input.first_frame_image_url,
                max_bytes=MAX_REMOTE_IMAGE_BYTES,
                field_name="SANA-WM first-frame image URL",
            )
            return _decode_image_bytes(
                image_bytes,
                field_name="SANA-WM first-frame image URL",
            )
        return self._load_default_first_frame()

    def _load_session_prompt(self, session_input: SanaWMSessionInput | None) -> str:
        if session_input is not None and session_input.prompt is not None:
            prompt = normalize_prompt_text(session_input.prompt)
        else:
            prompt = self._load_default_prompt()
        if not prompt:
            raise ValueError("SANA-WM prompt is empty.")
        return prompt

    def _reset_for_new_session_sync(
        self, session_input: SanaWMSessionInput | None
    ) -> None:
        if (
            session_input is None
            and self._current_image is not None
            and self._prompt is not None
        ):
            self._pose_integrator.reset()
            self._initialize_pipeline_cache_sync(
                image=self._current_image,
                prompt=self._prompt,
            )
            return
        self._current_image = self._load_session_first_frame(session_input)
        self._prompt = self._load_session_prompt(session_input)
        self._pose_integrator.reset()
        self._initialize_pipeline_cache_sync(image=self._current_image, prompt=self._prompt)

    def _parse_denoising_steps(self) -> list[int]:
        steps = [
            int(token.strip())
            for token in self.config.denoising_step_list.split(",")
            if token.strip()
        ]
        if len(steps) < 2 or steps[-1] != 0:
            raise ValueError("denoising_step_list must contain >=2 integers and end with 0")
        return steps

    def _resolve_generation_num_frames(self) -> int:
        return self.peek_generation_num_frames()

    def _initialize_pipeline_cache_sync(self, *, image: Image.Image, prompt: str) -> None:
        if self._upstream is None or self._pipeline is None:
            raise SanaWMRuntimeError("Runtime is not initialized.")
        if self._device is None:
            raise SanaWMRuntimeError("Runtime device is not initialized.")

        cropped, src_size, resized_size, crop_offset = (
            self._upstream.resize_and_center_crop(image)
        )
        self._intrinsics_vec4 = self._load_intrinsics_for_chunk(
            image=image,
            src_size=src_size,
            resized_size=resized_size,
            crop_offset=crop_offset,
            num_frames=1,
        )
        image_t = _pil_to_tensor(cropped, device=self._device)
        self._cache = self._pipeline.initialize_cache(
            text=[prompt],
            image=image_t,
            negative_text=self.config.negative_prompt,
            fps=int(self.config.fps),
        )
        self._ar_index = 0
        logger.info("Initialized native SANA-WM FlashDreams pipeline cache.")

    def _refresh_camera_conditioning_sync(self, state: SanaWMPersistentState) -> None:
        del state
        raise RuntimeError("SANA-WM camera conditioning is now produced by the pipeline encoder.")

    def _load_intrinsics_for_chunk(
        self,
        *,
        image: Image.Image,
        src_size: tuple[int, int],
        resized_size: tuple[int, int],
        crop_offset: tuple[int, int],
        num_frames: int,
    ) -> np.ndarray:
        if self._upstream is None:
            raise SanaWMRuntimeError("Runtime is not initialized.")

        if self.config.intrinsics_path is not None:
            intr_src = self._upstream.load_intrinsics(
                self.config.intrinsics_path, num_frames
            )
        else:
            intr_one = self._upstream.estimate_intrinsics_with_pi3x(
                image,
                self._device,
                logger,
            )
            intr_src = np.broadcast_to(intr_one, (num_frames, 4)).copy()
        return self._upstream.transform_intrinsics_for_crop(
            intr_src,
            src_size,
            resized_size,
            crop_offset,
        )

    def _generate_chunk_sync(
        self,
        frame_states: list[frozenset[str]],
        chunk_index: int,
        video_track: BufferedVideoTrack,
        loop: asyncio.AbstractEventLoop,
        progress_callback: Any | None,
    ) -> dict[str, object]:
        result, pixel_np = self._generate_chunk_payload_sync(
            frame_states,
            chunk_index,
            progress_callback=None,
        )
        chunk_tensor = (
            torch.from_numpy(np.ascontiguousarray(pixel_np))
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        future = asyncio.run_coroutine_threadsafe(video_track.enqueue_chunk(chunk_tensor), loop)
        enqueued_frames = int(future.result())
        if progress_callback is not None:
            progress_callback(
                {
                    "type": "server_log",
                    "message": f"Decoded SANA-WM chunk {int(chunk_index)} with {enqueued_frames} frame(s).",
                }
            )
        result["enqueued_frames"] = enqueued_frames
        return result

    def _generate_chunk_payload_sync(
        self,
        frame_states: list[frozenset[str]],
        chunk_index: int,
        progress_callback: Any | None = None,
    ) -> tuple[dict[str, object], np.ndarray]:
        if self._upstream is None or self._pipeline is None or self._cache is None:
            raise SanaWMRuntimeError("Runtime is not initialized.")
        if self._current_image is None or self._prompt is None:
            raise SanaWMRuntimeError("Runtime session input is not initialized.")
        if self._intrinsics_vec4 is None:
            raise SanaWMRuntimeError("Runtime intrinsics are not initialized.")

        ar_idx = self._ar_index
        expected_output_frames = self._pipeline.get_num_output_frames(ar_idx)
        if len(frame_states) != expected_output_frames:
            raise SanaWMRuntimeError(
                f"Expected {expected_output_frames} frame states for SANA-WM "
                f"chunk={chunk_index}, got {len(frame_states)}."
            )

        c2w = self._pose_integrator.integrate_frame_states(frame_states)
        if ar_idx > 0:
            c2w = c2w[1:]
        intrinsics = np.broadcast_to(
            self._intrinsics_vec4[0],
            (c2w.shape[0], 4),
        ).copy()
        camera_input = SanaWMCameraInput(
            poses=torch.from_numpy(c2w).to(device=self._device, dtype=torch.float32),
            intrinsics=torch.from_numpy(intrinsics).to(device=self._device, dtype=torch.float32),
        )

        wall_start = time.perf_counter()
        video_chunk = self._pipeline.generate(ar_idx, self._cache, input=camera_input)
        stats = self._pipeline.finalize(ar_idx, self._cache)
        pixel_np = (
            ((video_chunk.detach().float().cpu() + 1.0) * 127.5)
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .contiguous()
            .numpy()
        )
        if progress_callback is not None:
            progress_callback(
                {
                    "type": "server_log",
                    "message": f"Decoded SANA-WM chunk {int(chunk_index)} with {int(video_chunk.shape[0])} frame(s).",
                }
            )
        self._ar_index += 1
        result: dict[str, object] = {}
        result["end_to_end_seconds"] = time.perf_counter() - wall_start
        result["enqueued_frames"] = int(video_chunk.shape[0])
        result["chunk_index"] = int(chunk_index)
        result["n_pixel_frames"] = int(video_chunk.shape[0])
        result["stats"] = stats or {}
        result["num_condition_frames"] = int(c2w.shape[0])
        result["num_output_frame_states"] = int(len(frame_states))
        return result, pixel_np


@dataclass(slots=True)
class _ManagedSanaWMSession:
    runtime: SanaWMInferenceRuntime
    video_track: BufferedVideoTrack
    peer_connection: Any
    resampler: SanaWMKeyboardResampler
    control_channel: Any | None = None
    session_input: SanaWMSessionInput | None = None
    generation_task: asyncio.Task[Any] | None = None
    first_action_received: asyncio.Event = field(default_factory=asyncio.Event)
    pending_action_arrivals: deque[float] = field(default_factory=deque)
    last_client_message_at: float = 0.0
    liveness_task: asyncio.Task[Any] | None = None
    channel_open_timeout_task: asyncio.Task[Any] | None = None
    total_enqueued_frames: int = 0
    closed: bool = False

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        current_task = asyncio.current_task()
        if (
            self.liveness_task is not None
            and self.liveness_task is not current_task
            and not self.liveness_task.done()
        ):
            self.liveness_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.liveness_task
        self.liveness_task = None
        if (
            self.channel_open_timeout_task is not None
            and self.channel_open_timeout_task is not current_task
            and not self.channel_open_timeout_task.done()
        ):
            self.channel_open_timeout_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.channel_open_timeout_task
        self.channel_open_timeout_task = None
        if (
            self.generation_task is not None
            and self.generation_task is not current_task
            and not self.generation_task.done()
        ):
            self.generation_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.generation_task
        self.generation_task = None
        await self.video_track.close()
        await self.peer_connection.close()


@dataclass(slots=True)
class _ManagedSanaWMHTTPSession:
    runtime: SanaWMInferenceRuntime
    resampler: SanaWMKeyboardResampler
    session_id: str
    output_dir: Path
    generation_task: asyncio.Task[Any] | None = None
    held_keys: set[str] = field(default_factory=set)
    last_client_contact: float = 0.0
    pending_action_arrivals: deque[float] = field(default_factory=deque)
    total_enqueued_frames: int = 0
    chunk_index: int = 0
    requested_chunks: int = 0
    latest_chunk_url: str | None = None
    latest_chunk_index: int = -1
    latest_chunk_mime: str | None = None
    latest_error: str | None = None
    status: str = "idle"
    closed: bool = False

    def request_chunk(self) -> None:
        self.requested_chunks = max(self.requested_chunks, self.chunk_index + 1)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        current_task = asyncio.current_task()
        if (
            self.generation_task is not None
            and self.generation_task is not current_task
            and not self.generation_task.done()
        ):
            self.generation_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.generation_task
        self.generation_task = None

    def snapshot(self, *, fps: int, model: str) -> dict[str, object]:
        return {
            "transport": "http",
            "status": self.status,
            "session_id": self.session_id,
            "chunk_index": self.chunk_index,
            "requested_chunks": self.requested_chunks,
            "latest_chunk_index": self.latest_chunk_index,
            "latest_chunk_url": self.latest_chunk_url,
            "latest_chunk_mime": self.latest_chunk_mime,
            "held_keys": sorted(self.held_keys),
            "total_enqueued_frames": self.total_enqueued_frames,
            "fps": int(fps),
            "resolution": {"width": 1280, "height": 704},
            "model": model,
            "error": self.latest_error,
        }


class SanaWMWebRTCSessionManager:
    """Owns one active SANA-WM WebRTC session."""

    def __init__(
        self,
        *,
        runtime_config: SanaWMRuntimeConfig | None = None,
        client_liveness_timeout_s: float = DEFAULT_CLIENT_LIVENESS_TIMEOUT_S,
    ) -> None:
        if client_liveness_timeout_s <= 0:
            raise ValueError("client_liveness_timeout_s must be > 0")
        self.runtime_config = runtime_config or SanaWMRuntimeConfig()
        self.client_liveness_timeout_s = client_liveness_timeout_s
        self._runtime = SanaWMInferenceRuntime(config=self.runtime_config)
        self._runtime_ready = False
        self._warmup_complete = False
        self._active_session: _ManagedSanaWMSession | None = None
        self._http_session: _ManagedSanaWMHTTPSession | None = None
        self._pending_session_input: SanaWMSessionInput | None = None
        self._preload_lock = asyncio.Lock()
        self._session_lock = asyncio.Lock()
        self._http_lock = asyncio.Lock()

    def has_active_session(self) -> bool:
        webrtc_active = self._active_session is not None and not self._active_session.closed
        http_active = self._http_session is not None and not self._http_session.closed
        return webrtc_active or http_active

    def is_runtime_ready(self) -> bool:
        return self._runtime_ready

    def get_initial_scene(self) -> dict[str, object]:
        pending_input = self._pending_session_input
        prompt = (
            normalize_prompt_text(pending_input.prompt)
            if pending_input is not None and pending_input.prompt is not None
            else self._runtime._load_default_prompt()
        )
        image_url = (
            pending_input.first_frame_image_url
            if pending_input is not None and pending_input.first_frame_image_url
            else None
        )
        return {
            "first_frame_url": "/api/session/first_frame",
            "image_url": image_url,
            "default_image_url": None,
            "has_first_frame": True,
            "prompt": prompt,
            "input_source": "uploaded" if pending_input is not None else "default",
            "model": self.runtime_config.config_name,
            "resolution": {"width": 1280, "height": 704},
            "ice_servers": [{"urls": list(self.runtime_config.ice_server_urls)}],
        }

    def get_first_frame(self) -> SanaWMImagePayload:
        pending_input = self._pending_session_input
        if pending_input is not None and pending_input.first_frame_image_bytes:
            return SanaWMImagePayload(
                data=pending_input.first_frame_image_bytes,
                content_type=pending_input.first_frame_content_type,
            )
        if pending_input is not None and pending_input.first_frame_image_url:
            image_bytes, content_type = _read_remote_bytes(
                pending_input.first_frame_image_url,
                max_bytes=MAX_REMOTE_IMAGE_BYTES,
                field_name="SANA-WM first-frame image URL",
            )
            return SanaWMImagePayload(data=image_bytes, content_type=content_type)
        if self.runtime_config.image_path.exists():
            return SanaWMImagePayload(
                data=self.runtime_config.image_path.read_bytes(),
                content_type=_content_type_for_image_path(self.runtime_config.image_path),
            )
        return _image_to_jpeg_payload(self._runtime._load_default_first_frame())

    def set_pending_session_input(self, session_input: SanaWMSessionInput) -> None:
        if self.has_active_session():
            raise SessionBusyError("Cannot update SANA-WM input while a session is active.")
        if session_input.first_frame_image_bytes is not None:
            _decode_image_bytes(
                session_input.first_frame_image_bytes,
                field_name="Uploaded first-frame image",
            )
        image_url = None
        if (
            session_input.first_frame_image_bytes is None
            and session_input.first_frame_image_url is not None
        ):
            image_url = _validate_remote_url(
                session_input.first_frame_image_url,
                field_name="SANA-WM first-frame image URL",
            )

        current = self._pending_session_input
        self._pending_session_input = SanaWMSessionInput(
            prompt=(
                normalize_prompt_text(session_input.prompt)
                if session_input.prompt is not None
                else (current.prompt if current is not None else None)
            ),
            first_frame_image_bytes=(
                session_input.first_frame_image_bytes
                if session_input.first_frame_image_bytes is not None
                else (current.first_frame_image_bytes if current is not None else None)
            ),
            first_frame_image_url=(
                None
                if session_input.first_frame_image_bytes is not None
                else (
                    image_url
                    if image_url is not None
                    else (
                        current.first_frame_image_url if current is not None else None
                    )
                )
            ),
            first_frame_content_type=(
                session_input.first_frame_content_type
                if session_input.first_frame_image_bytes is not None
                else (
                    current.first_frame_content_type
                    if current is not None
                    else session_input.first_frame_content_type
                )
            ),
        )

    async def preload_runtime(self) -> None:
        async with self._preload_lock:
            if not self._runtime_ready:
                await self._runtime.initialize()
                self._runtime_ready = True
            if not self._warmup_complete:
                warmup_chunks = int(self.runtime_config.warmup_chunks)
                if warmup_chunks > 0:
                    await run_loopback_warmup_session(
                        num_chunks=warmup_chunks,
                        warmup_timeout_s=float(self.runtime_config.warmup_timeout_s),
                        create_answer=self._create_loopback_warmup_answer,
                        close_active_session=self.close_active_session,
                        label="SANA-WM WebRTC",
                        logger=logger,
                    )
                self._warmup_complete = True

    async def _create_loopback_warmup_answer(
        self, *, offer_sdp: str, offer_type: str
    ) -> dict[str, str]:
        async with self._session_lock:
            return await self._create_answer_with_runtime_ready_locked(
                offer_sdp=offer_sdp,
                offer_type=offer_type,
                rtc_configuration=RTCConfiguration(iceServers=[]),
                enable_liveness_watchdog=False,
            )

    async def create_answer(self, *, offer_sdp: str, offer_type: str) -> dict[str, str]:
        if not self._runtime_ready or not self._warmup_complete:
            await self.preload_runtime()
        await self.close_http_session()
        async with self._session_lock:
            if self._active_session is not None and not self._active_session.closed:
                raise SessionBusyError("A SANA-WM session is already active.")
            pending_input = self._pending_session_input
            answer = await self._create_answer_with_runtime_ready_locked(
                offer_sdp=offer_sdp,
                offer_type=offer_type,
                session_input=pending_input,
                rtc_configuration=_build_rtc_configuration(self.runtime_config.ice_server_urls),
            )
            self._pending_session_input = None
            return answer

    async def handle_http_action(self, *, action: dict[str, object]) -> dict[str, object]:
        event = str(action.get("event", "")).strip().lower()
        if event not in {"keydown", "keyup"}:
            raise ValueError("HTTP control action must use event='keydown' or 'keyup'.")
        key = str(action.get("key", "")).strip()
        normalized_key = _normalize_control_key(key)
        if normalized_key not in SANA_SUPPORTED_CONTROL_KEYS:
            raise ValueError("HTTP control action key must be WASD or an arrow key.")

        session = await self._ensure_http_session()
        now = asyncio.get_running_loop().time()
        session.last_client_contact = time.monotonic()
        accepted = session.resampler.on_edge(
            arrival_t=now,
            event=event,
            key=normalized_key,
        )
        if not accepted:
            raise ValueError("HTTP control action was not accepted.")
        session.pending_action_arrivals.append(now)
        if event == "keydown":
            session.held_keys.add(normalized_key)
            session.request_chunk()
        else:
            session.held_keys.discard(normalized_key)
        self._ensure_http_generation_task(session)
        logger.info(
            "Logged SANA-WM HTTP control event={} key={} requested_chunks={}",
            event,
            normalized_key,
            session.requested_chunks,
        )
        return session.snapshot(
            fps=int(self.runtime_config.fps),
            model=self.runtime_config.config_name,
        )

    async def request_http_chunk(self) -> dict[str, object]:
        session = await self._ensure_http_session()
        session.last_client_contact = time.monotonic()
        session.request_chunk()
        self._ensure_http_generation_task(session)
        return session.snapshot(
            fps=int(self.runtime_config.fps),
            model=self.runtime_config.config_name,
        )

    def get_http_status(self) -> dict[str, object]:
        session = self._http_session
        if session is None or session.closed:
            return {
                "transport": "http",
                "status": "inactive",
                "fps": int(self.runtime_config.fps),
                "resolution": {"width": 1280, "height": 704},
                "model": self.runtime_config.config_name,
            }
        session.last_client_contact = time.monotonic()
        return session.snapshot(
            fps=int(self.runtime_config.fps),
            model=self.runtime_config.config_name,
        )

    def get_http_chunk_path(self, filename: str) -> Path:
        clean_name = Path(filename).name
        if clean_name != filename or not clean_name.endswith(".mp4"):
            raise ValueError("Invalid SANA-WM HTTP chunk filename.")
        path = self.runtime_config.output_dir / "http_chunks" / clean_name
        if not path.exists():
            raise FileNotFoundError(clean_name)
        return path

    async def close_http_session(self) -> None:
        async with self._http_lock:
            if self._http_session is None:
                return
            session = self._http_session
            self._http_session = None
            await session.close()

    async def _ensure_http_session(self) -> _ManagedSanaWMHTTPSession:
        if not self._runtime_ready or not self._warmup_complete:
            await self.preload_runtime()
        async with self._http_lock:
            if self._http_session is not None and not self._http_session.closed:
                return self._http_session
            await self.close_active_session()
            pending_input = self._pending_session_input
            await self._runtime.reset_for_new_session(session_input=pending_input)
            self._pending_session_input = None
            output_dir = self.runtime_config.output_dir / "http_chunks"
            output_dir.mkdir(parents=True, exist_ok=True)
            session = _ManagedSanaWMHTTPSession(
                runtime=self._runtime,
                resampler=SanaWMKeyboardResampler(
                    fps=int(self.runtime_config.fps),
                    start_v=asyncio.get_running_loop().time(),
                ),
                session_id=uuid.uuid4().hex,
                output_dir=output_dir,
            )
            self._http_session = session
            return session

    @staticmethod
    def _http_should_generate(session: _ManagedSanaWMHTTPSession) -> bool:
        if session.requested_chunks > session.chunk_index:
            return True
        # Held keys keep the chunk pipeline full without per-chunk requests,
        # but only while the browser is still polling for results.
        client_idle_s = time.monotonic() - session.last_client_contact
        return bool(session.held_keys) and client_idle_s < HTTP_AUTO_CONTINUE_IDLE_S

    def _ensure_http_generation_task(self, session: _ManagedSanaWMHTTPSession) -> None:
        if session.closed or not self._http_should_generate(session):
            return
        if session.generation_task is None or session.generation_task.done():
            session.generation_task = asyncio.create_task(
                self._http_generation_worker(session=session)
            )

    async def _http_generation_worker(
        self, *, session: _ManagedSanaWMHTTPSession
    ) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not session.closed and self._http_should_generate(session):
                chunk_index = session.chunk_index
                session.status = "generating"
                session.latest_error = None
                num_output_frames = session.runtime.peek_output_frame_count()
                session.resampler.next_chunk_start_v = loop.time()
                frame_states = session.resampler.sample_frame_states(num_output_frames)
                try:
                    result, frames = await session.runtime.generate_chunk_frames(
                        frame_states=frame_states,
                        chunk_index=chunk_index,
                    )
                    filename = f"{session.session_id}_chunk_{chunk_index:06d}.mp4"
                    path = session.output_dir / filename
                    chunk_mime = await asyncio.to_thread(
                        _write_rgb_video,
                        frames,
                        path,
                        fps=int(self.runtime_config.fps),
                        encoder=self.runtime_config.streaming_encoder,
                        crf=int(self.runtime_config.streaming_crf),
                        preset=self.runtime_config.streaming_preset,
                    )
                except Exception as exc:
                    logger.exception("SANA-WM HTTP chunk generation failed.")
                    session.latest_error = str(exc)
                    session.status = "error"
                    return

                enqueued_frames = int(result.get("enqueued_frames", 0))
                session.total_enqueued_frames += enqueued_frames
                session.latest_chunk_index = chunk_index
                session.latest_chunk_url = f"/api/http/chunks/{filename}"
                session.latest_chunk_mime = chunk_mime
                session.chunk_index += 1
                session.status = "ready"
                logger.info(
                    "SANA-WM HTTP chunk done chunk={} frames={} url={}",
                    chunk_index,
                    enqueued_frames,
                    session.latest_chunk_url,
                )
        except asyncio.CancelledError:
            logger.info("SANA-WM HTTP generation worker cancelled.")
            raise

    async def _create_answer_with_runtime_ready_locked(
        self,
        *,
        offer_sdp: str,
        offer_type: str,
        session_input: SanaWMSessionInput | None = None,
        rtc_configuration: RTCConfiguration | None = None,
        enable_liveness_watchdog: bool = True,
    ) -> dict[str, str]:
        if self._active_session is not None and not self._active_session.closed:
            raise SessionBusyError("A SANA-WM session is already active.")
        if not self._runtime_ready:
            raise SanaWMRuntimeError("Runtime is not initialized.")

        await self._runtime.reset_for_new_session(session_input=session_input)

        peer_connection = RTCPeerConnection(rtc_configuration)
        output_frames = self._runtime.peek_output_frame_count()
        video_track = BufferedVideoTrack(
            fps=int(self.runtime_config.fps),
            maxsize=max(1, output_frames),
        )
        peer_connection.addTrack(video_track)
        loop = asyncio.get_running_loop()
        resampler = SanaWMKeyboardResampler(fps=int(self.runtime_config.fps), start_v=0.0)
        managed_session = _ManagedSanaWMSession(
            runtime=self._runtime,
            video_track=video_track,
            peer_connection=peer_connection,
            resampler=resampler,
            session_input=session_input,
            last_client_message_at=loop.time(),
        )
        self._active_session = managed_session
        if enable_liveness_watchdog:
            managed_session.liveness_task = asyncio.create_task(
                self._client_liveness_watchdog(managed_session=managed_session)
            )
            managed_session.channel_open_timeout_task = asyncio.create_task(
                self._channel_open_timeout_watchdog(managed_session=managed_session)
            )

        @peer_connection.on("datachannel")
        def on_datachannel(channel: Any) -> None:
            managed_session.control_channel = channel
            channel_open_v = asyncio.get_running_loop().time()
            managed_session.resampler.reset(start_v=channel_open_v)

            @channel.on("message")
            def on_message(message: Any) -> None:
                asyncio.create_task(
                    self._handle_datachannel_message(
                        managed_session=managed_session,
                        raw_message=message,
                    )
                )

            managed_session.generation_task = asyncio.create_task(
                self._generation_worker(managed_session=managed_session)
            )

            @channel.on("close")
            def on_close() -> None:
                logger.info("SANA-WM data channel closed; closing session.")
                asyncio.create_task(self.close_active_session())

        @peer_connection.on("connectionstatechange")
        async def on_connectionstatechange() -> None:
            if peer_connection.connectionState in {"failed", "disconnected", "closed"}:
                await self.close_active_session()

        try:
            offer = RTCSessionDescription(sdp=offer_sdp, type=offer_type)
            await peer_connection.setRemoteDescription(offer)
            answer = await peer_connection.createAnswer()
            await peer_connection.setLocalDescription(answer)
            await wait_for_ice_gathering_complete(peer_connection)
            local_description = peer_connection.localDescription
            if local_description is None:
                raise RuntimeError("Peer connection did not produce local description.")
            return {"sdp": local_description.sdp, "type": local_description.type}
        except Exception:
            logger.exception("SANA-WM WebRTC negotiation failed.")
            await managed_session.close()
            self._active_session = None
            raise

    async def close_active_session(self) -> None:
        async with self._session_lock:
            if self._active_session is None:
                return
            active_session = self._active_session
            self._active_session = None
            await active_session.close()

    async def reset_session(self) -> dict[str, object]:
        """Close active transport sessions and reinitialize the rollout cache."""
        if not self._runtime_ready:
            await self.preload_runtime()
        await self.close_active_session()
        await self.close_http_session()
        await self._runtime.reset_for_new_session(
            session_input=self._pending_session_input
        )
        logger.info("SANA-WM session reset; rollout cache reinitialized.")
        return self.get_initial_scene()

    async def shutdown(self) -> None:
        await self.close_active_session()
        await self.close_http_session()
        await self._runtime.close()
        self._runtime_ready = False
        self._warmup_complete = False

    async def _client_liveness_watchdog(
        self, *, managed_session: _ManagedSanaWMSession
    ) -> None:
        loop = asyncio.get_running_loop()
        try:
            while not managed_session.closed:
                elapsed_s = loop.time() - managed_session.last_client_message_at
                if elapsed_s >= self.client_liveness_timeout_s:
                    logger.warning(
                        "No SANA-WM client heartbeat/control message for {:.1f}s; closing session.",
                        elapsed_s,
                    )
                    await self.close_active_session()
                    return
                await asyncio.sleep(
                    min(
                        CLIENT_LIVENESS_CHECK_INTERVAL_S,
                        self.client_liveness_timeout_s - elapsed_s,
                    )
                )
        except asyncio.CancelledError:
            raise

    async def _channel_open_timeout_watchdog(
        self, *, managed_session: _ManagedSanaWMSession
    ) -> None:
        try:
            await asyncio.sleep(WEBRTC_CHANNEL_OPEN_TIMEOUT_S)
            if managed_session.closed or managed_session.control_channel is not None:
                return
            logger.warning(
                "SANA-WM WebRTC data channel did not open within {:.1f}s; closing session.",
                WEBRTC_CHANNEL_OPEN_TIMEOUT_S,
            )
            await self.close_active_session()
        except asyncio.CancelledError:
            raise

    async def _handle_datachannel_message(
        self,
        *,
        managed_session: _ManagedSanaWMSession,
        raw_message: Any,
    ) -> None:
        channel = managed_session.control_channel
        if channel is None or managed_session.closed:
            return
        managed_session.last_client_message_at = asyncio.get_running_loop().time()
        if not isinstance(raw_message, str):
            self._send_json(channel, {"type": "error", "message": "Expected text payload."})
            return
        try:
            payload = json.loads(raw_message)
        except json.JSONDecodeError:
            self._send_json(channel, {"type": "error", "message": "Invalid JSON payload."})
            return
        if not isinstance(payload, dict):
            self._send_json(channel, {"type": "error", "message": "Payload must be a JSON object."})
            return

        message_type = str(payload.get("type", "")).strip().lower()
        if message_type == "heartbeat":
            return
        if message_type == "disconnect":
            await self.close_active_session()
            return
        if message_type != "action":
            self._send_json(
                channel,
                {
                    "type": "error",
                    "message": "Unsupported message type, expected 'action', "
                    "'heartbeat', or 'disconnect'.",
                },
            )
            return

        action_payload = payload.get("action", payload)
        if not isinstance(action_payload, dict):
            self._send_json(
                channel, {"type": "error", "message": "'action' must be an object."}
            )
            return

        event = str(action_payload.get("event", "")).strip().lower()
        if event == "step":
            logger.debug("Ignoring legacy SANA-WM 'step' control payload.")
            return
        if event not in {"keydown", "keyup"}:
            self._send_json(
                channel,
                {
                    "type": "error",
                    "message": f"Unsupported event={event!r}; expected 'keydown' or 'keyup'.",
                },
            )
            return

        key = str(action_payload.get("key", "")).strip()
        normalized_key = _normalize_control_key(key)
        if normalized_key not in SANA_SUPPORTED_CONTROL_KEYS:
            self._send_json(
                channel,
                {
                    "type": "error",
                    "message": (
                        f"Unsupported key={key!r}; expected WASD or arrow keys."
                    ),
                },
            )
            return

        arrival_t = asyncio.get_running_loop().time()
        accepted = managed_session.resampler.on_edge(
            arrival_t=arrival_t,
            event=event,
            key=normalized_key,
        )
        if not accepted:
            self._send_json(
                channel,
                {"type": "error", "message": "Control event was not accepted."},
            )
            return
        managed_session.pending_action_arrivals.append(arrival_t)
        managed_session.first_action_received.set()
        logger.info(
            "Logged SANA-WM control event={} key={} arrival_t={:.3f} log_size={}",
            event,
            normalized_key,
            arrival_t,
            managed_session.resampler.event_log_size(),
        )

    async def _generation_worker(
        self,
        *,
        managed_session: _ManagedSanaWMSession,
    ) -> None:
        loop = asyncio.get_running_loop()
        runtime = managed_session.runtime
        resampler = managed_session.resampler
        video_track = managed_session.video_track

        def send_progress(payload: dict[str, object]) -> None:
            channel = managed_session.control_channel
            if channel is not None:
                loop.call_soon_threadsafe(self._send_json, channel, payload)

        logger.info("SANA-WM generation worker idle; waiting for first action.")
        try:
            await managed_session.first_action_received.wait()
        except asyncio.CancelledError:
            logger.info("SANA-WM generation worker cancelled before first action.")
            raise
        if managed_session.closed:
            return

        resampler.next_chunk_start_v = loop.time()
        logger.info(
            "First SANA-WM action received; starting continuous generation at start_v={:.3f}",
            resampler.next_chunk_start_v,
        )

        chunk_index = 0
        try:
            while not managed_session.closed:
                num_output_frames = runtime.peek_output_frame_count()
                chunk_duration = num_output_frames * resampler.dt
                trigger_wall = resampler.next_chunk_start_v + chunk_duration
                delay = trigger_wall - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                if managed_session.closed:
                    break

                now = loop.time()
                lag = now - (resampler.next_chunk_start_v + chunk_duration)
                if lag > chunk_duration:
                    skipped_to = now - chunk_duration
                    logger.warning(
                        "SANA-WM control timeline lagging wall by {:.3f}s; "
                        "skipping next_chunk_start_v {:.3f} -> {:.3f}.",
                        lag,
                        resampler.next_chunk_start_v,
                        skipped_to,
                    )
                    resampler.next_chunk_start_v = skipped_to

                t_before_gen = loop.time()
                frame_states = resampler.sample_frame_states(num_output_frames)
                chunk_end_v = resampler.next_chunk_start_v
                consumed_action_arrivals: list[float] = []
                while (
                    managed_session.pending_action_arrivals
                    and managed_session.pending_action_arrivals[0] <= chunk_end_v
                ):
                    consumed_action_arrivals.append(
                        managed_session.pending_action_arrivals.popleft()
                    )

                try:
                    result = await runtime.generate_chunk(
                        frame_states=frame_states,
                        chunk_index=chunk_index,
                        video_track=video_track,
                        loop=loop,
                        progress_callback=send_progress,
                    )
                except Exception as exc:
                    logger.exception("SANA-WM chunk generation failed.")
                    channel = managed_session.control_channel
                    if channel is not None:
                        self._send_json(channel, {"type": "error", "message": str(exc)})
                    continue

                t_after_gen = loop.time()
                enqueued_frames = int(result.get("enqueued_frames", 0))
                managed_session.total_enqueued_frames += enqueued_frames
                gen_ms = (t_after_gen - t_before_gen) * 1000.0
                play_ms = enqueued_frames * 1000.0 / float(video_track.fps)
                lag_ms = (t_after_gen - resampler.next_chunk_start_v) * 1000.0
                control_latency_ms = (
                    (t_after_gen - consumed_action_arrivals[0]) * 1000.0
                    if consumed_action_arrivals
                    else None
                )

                logger.debug(
                    "SANA-WM chunk done chunk={} frames={} enqueued={} "
                    "gen_ms={:.1f} play_ms={:.1f} queue_depth={} lag_ms={:.1f} "
                    "consumed_actions={}",
                    chunk_index,
                    int(result.get("n_pixel_frames", 0)),
                    enqueued_frames,
                    gen_ms,
                    play_ms,
                    video_track.qsize(),
                    lag_ms,
                    len(consumed_action_arrivals),
                )

                channel = managed_session.control_channel
                if channel is not None:
                    payload: dict[str, object] = {
                        "type": "chunk_done",
                        "chunk_index": chunk_index,
                        "num_frames": int(result.get("n_pixel_frames", 0)),
                        "enqueued_frames": enqueued_frames,
                        "total_enqueued_frames": managed_session.total_enqueued_frames,
                        "fps": int(self.runtime_config.fps),
                        "resolution": {"width": 1280, "height": 704},
                        "model": self.runtime_config.config_name,
                        "gen_ms": round(gen_ms, 1),
                        "play_ms": round(play_ms, 1),
                        "queue_depth": video_track.qsize(),
                        "lag_ms": round(lag_ms, 1),
                        "consumed_actions": len(consumed_action_arrivals),
                    }
                    if control_latency_ms is not None:
                        payload["latency_ms"] = round(control_latency_ms, 1)
                        payload["control_latency_ms"] = round(control_latency_ms, 1)
                    self._send_json(channel, payload)
                chunk_index += 1
        except asyncio.CancelledError:
            logger.info("SANA-WM generation worker cancelled.")
            raise

    @staticmethod
    def _send_json(channel: Any, payload: dict[str, object]) -> None:
        try:
            channel.send(json.dumps(payload))
        except Exception:
            return
