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

"""SANA-WM WebRTC server entry point."""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path
from typing import Protocol, cast

import torch
from aiohttp import web
from aiohttp.multipart import BodyPartReader
from loguru import logger

from flashdreams.core.distributed import configure_loguru_for_distributed
from flashdreams.serving.network import get_external_ip
from flashdreams.serving.webrtc.server import (
    SESSION_MANAGER_KEY,
    SessionBusyError,
    WebRTCSessionManager,
    create_webrtc_app,
)
from sana_wm.config import DEFAULT_DEMO_IMAGE, DEFAULT_DEMO_INTRINSICS, DEFAULT_DEMO_PROMPT
from sana_wm.webrtc.session import (
    DEFAULT_DENOISING_STEP_LIST,
    DEFAULT_PUBLIC_ICE_SERVER_URLS,
    MAX_UPLOAD_IMAGE_BYTES,
    SanaWMImagePayload,
    SanaWMRuntimeConfig,
    SanaWMRuntimeError,
    SanaWMSessionInput,
    SanaWMWebRTCSessionManager,
    normalize_prompt_text,
)

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_PROMPT_CHARS = 2_000


class SanaWMSessionManager(WebRTCSessionManager, Protocol):
    def get_initial_scene(self) -> dict[str, object]: ...
    def get_first_frame(self) -> SanaWMImagePayload: ...
    def set_pending_session_input(self, session_input: SanaWMSessionInput) -> None: ...
    async def handle_http_action(self, *, action: dict[str, object]) -> dict[str, object]: ...
    async def request_http_chunk(self) -> dict[str, object]: ...
    def get_http_status(self) -> dict[str, object]: ...
    def get_http_chunk_path(self, filename: str) -> Path: ...
    async def close_http_session(self) -> None: ...
    async def reset_session(self) -> dict[str, object]: ...


def _get_sana_wm_manager(app: web.Application) -> SanaWMSessionManager:
    return cast(SanaWMSessionManager, app[SESSION_MANAGER_KEY])


def configure_logging() -> None:
    configure_loguru_for_distributed(world_rank=0)
    for logger_name in ("aioice", "aioice.ice", "aiortc"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "SANA-WM WebRTC server: serves /request_session and streams "
            "continuous WASD/arrow-key camera-control chunks over WebRTC."
        )
    )
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument(
        "--config-name",
        "--config_name",
        type=str,
        default="sana-wm-streaming-1600m-720p",
        help="SANA-WM pipeline config preset from PIPELINE_CONFIGS.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", "--num_frames", type=int, default=25)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--image-path", "--image_path", type=Path, default=DEFAULT_DEMO_IMAGE)
    parser.add_argument("--prompt-path", "--prompt_path", type=Path, default=DEFAULT_DEMO_PROMPT)
    parser.add_argument(
        "--intrinsics-path",
        "--intrinsics_path",
        type=Path,
        default=DEFAULT_DEMO_INTRINSICS,
    )
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=Path("outputs/sana_wm_webrtc"))
    parser.add_argument(
        "--streaming-encoder",
        "--streaming_encoder",
        type=str,
        default="libx264",
        help="HTTP fallback video encoder, e.g. libx264 or h264_nvenc.",
    )
    parser.add_argument(
        "--streaming-crf",
        "--streaming_crf",
        type=int,
        default=18,
        help="HTTP fallback H.264 quality knob: lower is higher quality/larger chunks.",
    )
    parser.add_argument(
        "--streaming-preset",
        "--streaming_preset",
        type=str,
        default="ultrafast",
        help="HTTP fallback encoder preset. h264_nvenc maps ultrafast to p1.",
    )
    parser.add_argument(
        "--ice-server",
        "--ice_server",
        action="append",
        default=None,
        help=(
            "ICE server URL for WebRTC, e.g. stun:host:port or turn:host:port. "
            "Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--no-default-ice-servers",
        "--no_default_ice_servers",
        action="store_true",
        help="Do not use the built-in public STUN servers.",
    )
    parser.add_argument(
        "--client-liveness-timeout-s",
        "--client_liveness_timeout_s",
        type=float,
        default=300.0,
        help="Seconds without heartbeat/control messages before closing the peer session.",
    )
    parser.add_argument(
        "--warmup-chunks",
        "--warmup_chunks",
        type=int,
        default=3,
        help=(
            "Loopback warmup chunks generated at startup so torch.compile "
            "warmup does not stall the first user chunk. 0 disables warmup."
        ),
    )
    parser.add_argument(
        "--refiner-sigmas",
        "--refiner_sigmas",
        type=str,
        default="0.909375,0.725,0.421875,0.0",
        help=(
            "Comma-separated refiner Euler sigma schedule ending with 0.0. Each "
            "step costs one refiner forward (~0.35 s/chunk at 720p); e.g. "
            "'0.909375,0.421875,0.0' (2-step) or '0.909375,0.0' (1-step) lowers "
            "per-chunk latency at some refinement-quality cost."
        ),
    )
    parser.add_argument(
        "--denoising-step-list",
        "--denoising_step_list",
        type=str,
        default=DEFAULT_DENOISING_STEP_LIST,
        help=(
            "Comma-separated stage-1 FlowMatch timesteps ending with 0. "
            "Fewer steps are faster but lower quality, e.g. '1000,0'."
        ),
    )
    parser.add_argument(
        "--skip-refiner",
        "--skip_refiner",
        action="store_true",
        help=(
            "Skip the LTX2 refiner and decode stage-1 latents directly through "
            "the causal VAE. This is lower quality but removes refiner latency."
        ),
    )
    parser.add_argument(
        "--no-refiner-compile",
        "--no_refiner_compile",
        action="store_true",
        help="Disable torch.compile for the LTX2 refiner transformer.",
    )
    parser.add_argument(
        "--no-refiner-cuda-graph",
        "--no_refiner_cuda_graph",
        action="store_true",
        help="Disable CUDA Graph replay for steady-state refiner predict steps.",
    )
    parser.add_argument(
        "--stage1-cuda-graph",
        "--stage1_cuda_graph",
        dest="stage1_cuda_graph",
        action="store_true",
        default=True,
        help=(
            "Enable CUDA Graph replay for the steady-state "
            "Stage-1 denoise path."
        ),
    )
    parser.add_argument(
        "--no-stage1-cuda-graph",
        "--no_stage1_cuda_graph",
        dest="stage1_cuda_graph",
        action="store_false",
        help="Keep Stage-1 denoise on the eager path.",
    )
    parser.add_argument(
        "--no-stage1-compile",
        "--no_stage1_compile",
        action="store_true",
        help="Disable torch.compile for the Stage-1 DiT network.",
    )
    return parser.parse_args()


def build_runtime_config(args: argparse.Namespace) -> SanaWMRuntimeConfig:
    if args.fps <= 0:
        raise ValueError("--fps must be > 0")
    if args.num_frames <= 1:
        raise ValueError("--num-frames must be > 1")
    ice_server_urls = tuple(args.ice_server or ())
    if not args.no_default_ice_servers:
        ice_server_urls = (*DEFAULT_PUBLIC_ICE_SERVER_URLS, *ice_server_urls)
    refiner_sigmas = tuple(
        float(v.strip()) for v in str(args.refiner_sigmas).split(",") if v.strip()
    )
    if len(refiner_sigmas) < 2 or refiner_sigmas[-1] != 0.0:
        raise ValueError("--refiner-sigmas must list >=2 descending values ending with 0.0")
    return SanaWMRuntimeConfig(
        config_name=args.config_name,
        device=args.device,
        seed=args.seed,
        image_path=args.image_path,
        prompt_path=args.prompt_path,
        intrinsics_path=args.intrinsics_path,
        num_frames=args.num_frames,
        fps=args.fps,
        output_dir=args.output_dir,
        streaming_encoder=args.streaming_encoder,
        streaming_crf=int(args.streaming_crf),
        streaming_preset=args.streaming_preset,
        ice_server_urls=ice_server_urls,
        warmup_chunks=max(0, int(args.warmup_chunks)),
        refiner_sigmas=refiner_sigmas,
        denoising_step_list=args.denoising_step_list,
        skip_refiner=bool(args.skip_refiner),
        compile_refiner=not bool(args.no_refiner_compile),
        refiner_cuda_graph=not bool(args.no_refiner_cuda_graph),
        stage1_cuda_graph=bool(args.stage1_cuda_graph),
        stage1_compile_network=not bool(getattr(args, "no_stage1_compile", False)),
    )


def create_app(
    *,
    request_session_url: str,
    session_manager: WebRTCSessionManager | None = None,
) -> web.Application:
    manager = session_manager or SanaWMWebRTCSessionManager()
    app = create_webrtc_app(
        web_dir=WEB_DIR,
        session_manager=manager,
        preload_name="SANA-WM",
        request_session_url=request_session_url,
    )
    app.router.add_get("/api/session/initial_scene", _initial_scene)
    app.router.add_get("/api/session/first_frame", _first_frame)
    app.router.add_post("/api/session/input", _session_input)
    app.router.add_post("/api/session/reset", _session_reset)
    app.router.add_post("/api/http/action", _http_action)
    app.router.add_post("/api/http/chunk", _http_chunk)
    app.router.add_get("/api/http/status", _http_status)
    app.router.add_post("/api/http/disconnect", _http_disconnect)
    app.router.add_get("/api/http/chunks/{filename}", _http_chunk_file)
    return app


async def _initial_scene(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    return web.json_response(manager.get_initial_scene())


async def _first_frame(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    payload = manager.get_first_frame()
    if not isinstance(payload, SanaWMImagePayload):
        raise web.HTTPInternalServerError(reason="Invalid SANA-WM first-frame payload.")
    return web.Response(body=payload.data, content_type=payload.content_type)


async def _read_upload_bytes(field: BodyPartReader) -> bytes:
    data = bytearray()
    while True:
        chunk = await field.read_chunk(size=64 * 1024)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > MAX_UPLOAD_IMAGE_BYTES:
            raise web.HTTPRequestEntityTooLarge(
                max_size=MAX_UPLOAD_IMAGE_BYTES,
                actual_size=len(data),
            )
    return bytes(data)


async def _session_reset(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    try:
        scene = await manager.reset_session()
    except SanaWMRuntimeError as exc:
        raise web.HTTPServiceUnavailable(reason=str(exc)) from exc
    return web.json_response(scene)


async def _session_input(request: web.Request) -> web.StreamResponse:
    prompt: str | None = None
    image_bytes: bytes | None = None
    image_url: str | None = None
    image_content_type = "image/jpeg"

    if request.content_type.startswith("multipart/"):
        try:
            reader = await request.multipart()
        except Exception as exc:
            raise web.HTTPBadRequest(reason="Expected multipart session input.") from exc

        while True:
            field = await reader.next()
            if field is None:
                break
            if not isinstance(field, BodyPartReader):
                continue
            if field.name == "prompt":
                prompt = normalize_prompt_text(await field.text())
                if len(prompt) > MAX_PROMPT_CHARS:
                    raise web.HTTPBadRequest(
                        reason=f"Prompt must be <= {MAX_PROMPT_CHARS} characters."
                    )
                continue
            if field.name == "image_url":
                image_url = (await field.text()).strip() or None
                continue
            if field.name == "image" and field.filename:
                image_content_type = field.headers.get("Content-Type", "application/octet-stream")
                if not image_content_type.startswith("image/"):
                    raise web.HTTPBadRequest(reason="Uploaded first frame must be an image.")
                image_bytes = await _read_upload_bytes(field)
                if not image_bytes:
                    raise web.HTTPBadRequest(reason="Uploaded first-frame image is empty.")
    else:
        form = await request.post()
        prompt_raw = form.get("prompt")
        image_url_raw = form.get("image_url")
        if isinstance(prompt_raw, str):
            prompt = normalize_prompt_text(prompt_raw)
            if len(prompt) > MAX_PROMPT_CHARS:
                raise web.HTTPBadRequest(
                    reason=f"Prompt must be <= {MAX_PROMPT_CHARS} characters."
                )
        if isinstance(image_url_raw, str):
            image_url = image_url_raw.strip() or None

    if image_bytes is not None:
        image_url = None
    if not prompt and image_bytes is None and image_url is None:
        raise web.HTTPBadRequest(
            reason="Upload a prompt, an image file, an image URL, or a combination."
        )

    manager = _get_sana_wm_manager(request.app)
    try:
        manager.set_pending_session_input(
            SanaWMSessionInput(
                prompt=prompt or None,
                first_frame_image_bytes=image_bytes,
                first_frame_image_url=image_url,
                first_frame_content_type=image_content_type,
            )
        )
    except SessionBusyError as exc:
        raise web.HTTPConflict(reason=str(exc)) from exc
    except ValueError as exc:
        raise web.HTTPBadRequest(reason=str(exc)) from exc
    return web.json_response(manager.get_initial_scene())


async def _read_json_object(request: web.Request) -> dict[str, object]:
    try:
        payload = await request.json()
    except Exception as exc:
        raise web.HTTPBadRequest(reason="Expected JSON payload.") from exc
    if not isinstance(payload, dict):
        raise web.HTTPBadRequest(reason="Payload must be a JSON object.")
    return payload


async def _http_action(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    payload = await _read_json_object(request)
    action = payload.get("action", payload)
    if not isinstance(action, dict):
        raise web.HTTPBadRequest(reason="'action' must be an object.")
    try:
        result = await manager.handle_http_action(action=action)
    except ValueError as exc:
        raise web.HTTPBadRequest(reason=str(exc)) from exc
    return web.json_response(result)


async def _http_chunk(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    return web.json_response(await manager.request_http_chunk())


async def _http_status(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    return web.json_response(manager.get_http_status())


async def _http_disconnect(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    await manager.close_http_session()
    return web.json_response(manager.get_http_status())


async def _http_chunk_file(request: web.Request) -> web.StreamResponse:
    manager = _get_sana_wm_manager(request.app)
    filename = request.match_info["filename"]
    try:
        path = manager.get_http_chunk_path(filename)
    except FileNotFoundError as exc:
        raise web.HTTPNotFound(reason="SANA-WM HTTP chunk was not found.") from exc
    except ValueError as exc:
        raise web.HTTPBadRequest(reason=str(exc)) from exc
    return web.FileResponse(path, headers={"Cache-Control": "no-store"})


def main() -> None:
    configure_logging()
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SANA-WM WebRTC serving.")
    runtime_config = build_runtime_config(args)
    session_manager = SanaWMWebRTCSessionManager(
        runtime_config=runtime_config,
        client_liveness_timeout_s=args.client_liveness_timeout_s,
    )
    external_ip = get_external_ip()
    app = create_app(
        session_manager=session_manager,
        request_session_url=f"http://{external_ip}:{args.port}/request_session",
    )
    logger.info("Starting SANA-WM WebRTC server on external IP: {}", external_ip)
    try:
        web.run_app(app, host=args.host, port=args.port)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
