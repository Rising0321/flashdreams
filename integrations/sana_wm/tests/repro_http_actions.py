# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive SANA-WM's deployed HTTP-control fallback like the browser UI.

This script intentionally talks to the WebRTC/HTTP server over its public
routes instead of importing the runtime directly:

* ``GET /request_session`` primes the same page used by a browser.
* ``POST /api/http/action`` sends keydown/keyup events.
* ``GET /api/http/status`` waits for generated chunks.
* ``GET /api/http/chunks/<file>`` downloads the fragmented MP4 chunks.

The downloaded chunks are stitched into one local MP4 for inspection.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from urllib.parse import urljoin

import aiohttp
import cv2

DEFAULT_ACTIONS = (
    "w",
    "d",
    "w",
    "right",
    "w",
    "up",
    "a",
    "left",
    "s",
    "down",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate browser HTTP controls and save a SANA-WM video."
    )
    parser.add_argument("server", nargs="?", default="http://127.0.0.1:6006")
    parser.add_argument(
        "--actions",
        type=str,
        default=",".join(DEFAULT_ACTIONS),
        help="Comma-separated control keys; default has 10 action segments.",
    )
    parser.add_argument("--hold-s", type=float, default=0.35)
    parser.add_argument("--poll-s", type=float, default=0.5)
    parser.add_argument("--chunk-timeout-s", type=float, default=240.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/sana_wm_http_actions"),
    )
    parser.add_argument("--output-name", type=str, default="http_actions_10")
    parser.add_argument("--fps", type=float, default=16.0)
    return parser.parse_args()


async def _json_request(
    session: aiohttp.ClientSession,
    method: str,
    url: str,
    **kwargs: object,
) -> dict[str, object]:
    async with session.request(method, url, **kwargs) as response:
        text = await response.text()
        if response.status >= 400:
            raise RuntimeError(f"{method} {url} failed {response.status}: {text[:500]}")
        data = json.loads(text)
        if not isinstance(data, dict):
            raise RuntimeError(f"{method} {url} returned non-object JSON: {text[:500]}")
        return data


async def _send_action(
    session: aiohttp.ClientSession,
    server: str,
    *,
    event: str,
    key: str,
) -> dict[str, object]:
    return await _json_request(
        session,
        "POST",
        urljoin(server, "/api/http/action"),
        json={"action": {"event": event, "key": key}},
    )


async def _wait_for_chunk(
    session: aiohttp.ClientSession,
    server: str,
    *,
    target_index: int,
    poll_s: float,
    timeout_s: float,
) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    last_status: dict[str, object] = {}
    while time.monotonic() < deadline:
        status = await _json_request(session, "GET", urljoin(server, "/api/http/status"))
        last_status = status
        if status.get("status") == "error":
            raise RuntimeError(f"server entered error state: {status}")
        latest_index = int(status.get("latest_chunk_index", -1))
        latest_url = status.get("latest_chunk_url")
        if latest_index >= target_index and isinstance(latest_url, str) and latest_url:
            return status
        await asyncio.sleep(poll_s)
    raise TimeoutError(f"timed out waiting for chunk {target_index}: {last_status}")


async def _download_chunk(
    session: aiohttp.ClientSession,
    server: str,
    *,
    chunk_url: str,
    output_path: Path,
) -> None:
    async with session.get(urljoin(server, chunk_url)) as response:
        if response.status >= 400:
            text = await response.text()
            raise RuntimeError(
                f"GET {chunk_url} failed {response.status}: {text[:500]}"
            )
        output_path.write_bytes(await response.read())


def _concat_chunks(*, chunks: list[Path], output_path: Path, fps: float) -> int:
    writer: cv2.VideoWriter | None = None
    frame_count = 0
    try:
        for chunk in chunks:
            cap = cv2.VideoCapture(str(chunk))
            if not cap.isOpened():
                raise RuntimeError(f"OpenCV failed to read chunk: {chunk}")
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if writer is None:
                        height, width = frame.shape[:2]
                        writer = cv2.VideoWriter(
                            str(output_path),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            float(fps),
                            (int(width), int(height)),
                        )
                        if not writer.isOpened():
                            raise RuntimeError(
                                f"OpenCV failed to open writer: {output_path}"
                            )
                    writer.write(frame)
                    frame_count += 1
            finally:
                cap.release()
    finally:
        if writer is not None:
            writer.release()
    if frame_count <= 0:
        raise RuntimeError("No frames were decoded from downloaded chunks.")
    return frame_count


async def _run(args: argparse.Namespace) -> None:
    server = args.server.rstrip("/")
    actions = [item.strip() for item in str(args.actions).split(",") if item.strip()]
    if len(actions) < 10:
        raise ValueError("--actions must contain at least 10 action segments.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = args.output_dir / f"{args.output_name}_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    final_video = args.output_dir / f"{args.output_name}.mp4"
    summary_path = args.output_dir / f"{args.output_name}_summary.json"

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30, sock_read=None)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(urljoin(server, "/request_session")) as response:
            html = await response.text()
            if response.status != 200 or "request_session" not in html:
                raise RuntimeError(
                    f"/request_session failed {response.status}: {html[:200]}"
                )

        initial_scene = await _json_request(
            session,
            "GET",
            urljoin(server, "/api/session/initial_scene"),
        )
        print(f"initial_scene keys={sorted(initial_scene)}", flush=True)

        downloaded: list[Path] = []
        action_log: list[dict[str, object]] = []
        for index, key in enumerate(actions):
            print(f"action {index:02d}: keydown {key}", flush=True)
            status = await _send_action(session, server, event="keydown", key=key)
            target_index = int(status.get("chunk_index", index))
            await asyncio.sleep(float(args.hold_s))
            print(f"action {index:02d}: keyup {key}", flush=True)
            await _send_action(session, server, event="keyup", key=key)
            ready = await _wait_for_chunk(
                session,
                server,
                target_index=target_index,
                poll_s=float(args.poll_s),
                timeout_s=float(args.chunk_timeout_s),
            )
            chunk_url = str(ready["latest_chunk_url"])
            chunk_path = chunks_dir / f"chunk_{target_index:06d}.mp4"
            await _download_chunk(
                session,
                server,
                chunk_url=chunk_url,
                output_path=chunk_path,
            )
            downloaded.append(chunk_path)
            action_log.append(
                {
                    "action_index": index,
                    "key": key,
                    "target_chunk_index": target_index,
                    "latest_chunk_index": int(ready.get("latest_chunk_index", -1)),
                    "chunk_url": chunk_url,
                    "chunk_path": str(chunk_path),
                    "status": ready.get("status"),
                    "total_enqueued_frames": ready.get("total_enqueued_frames"),
                }
            )
            print(
                f"action {index:02d}: downloaded {chunk_path} "
                f"latest={ready.get('latest_chunk_index')} "
                f"frames={ready.get('total_enqueued_frames')}",
                flush=True,
            )

        await _json_request(session, "POST", urljoin(server, "/api/http/disconnect"))

    frames = _concat_chunks(chunks=downloaded, output_path=final_video, fps=float(args.fps))
    summary = {
        "server": server,
        "actions": actions,
        "num_actions": len(actions),
        "num_chunks": len(downloaded),
        "frames": frames,
        "fps": float(args.fps),
        "video_path": str(final_video),
        "chunks": [str(path) for path in downloaded],
        "action_log": action_log,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote video={final_video} frames={frames}", flush=True)
    print(f"wrote summary={summary_path}", flush=True)


def main() -> None:
    asyncio.run(_run(_parse_args()))


if __name__ == "__main__":
    main()
