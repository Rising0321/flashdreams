# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Headless WebRTC client that mimics the browser session against a local server."""

from __future__ import annotations

import asyncio
import json
import sys
import time

import aiohttp
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

SERVER = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:6006"
RUN_SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0


async def main() -> None:
    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    channel = pc.createDataChannel("controls", ordered=True)
    pc.addTransceiver("video", direction="recvonly")

    frames = 0
    last_log = time.monotonic()

    @pc.on("track")
    def on_track(track):
        print(f"client: got track kind={track.kind}", flush=True)

        async def consume():
            nonlocal frames, last_log
            while True:
                frame = await track.recv()
                frames += 1
                now = time.monotonic()
                if now - last_log > 2.0:
                    print(
                        f"client: frames={frames} latest={frame.width}x{frame.height}",
                        flush=True,
                    )
                    last_log = now

        asyncio.ensure_future(consume())

    @channel.on("open")
    def on_open():
        print("client: datachannel open; sending keydown w", flush=True)
        channel.send(json.dumps({"type": "action", "action": {"event": "keydown", "key": "w"}}))

    @channel.on("message")
    def on_message(msg):
        print(f"client: server msg: {msg[:300]}", flush=True)

    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)
    # aiortc gathers ICE during setLocalDescription.
    async with aiohttp.ClientSession() as http:
        async with http.post(
            f"{SERVER}/api/webrtc/offer",
            json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            print("client: offer status", resp.status, flush=True)
            if resp.status != 200:
                print(await resp.text(), flush=True)
                return
            answer = await resp.json()
    await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))

    start = time.monotonic()
    sent_keyup = False
    while time.monotonic() - start < RUN_SECONDS:
        await asyncio.sleep(2.0)
        if channel.readyState == "open":
            channel.send(json.dumps({"type": "heartbeat", "t": time.time()}))
            if not sent_keyup and time.monotonic() - start > 20.0:
                channel.send(
                    json.dumps({"type": "action", "action": {"event": "keyup", "key": "w"}})
                )
                channel.send(
                    json.dumps({"type": "action", "action": {"event": "keydown", "key": "d"}})
                )
                print("client: switched to keydown d", flush=True)
                sent_keyup = True
        print(
            f"client: t={time.monotonic() - start:.0f}s conn={pc.connectionState} "
            f"frames={frames}",
            flush=True,
        )
    if channel.readyState == "open":
        channel.send(json.dumps({"type": "disconnect"}))
    await pc.close()
    print(f"client: DONE total_frames={frames}", flush=True)


asyncio.run(main())
