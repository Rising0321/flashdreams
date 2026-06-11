<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# flashdreams-sana-wm

SANA-WM streaming runner plugin for FlashDreams. The current integration
wraps the upstream SANA three-stage streaming pipeline and exposes it through
`flashdreams-run`.

```bash
uv run --package flashdreams-sana-wm flashdreams-run \
  sana-wm-streaming-1600m-720p \
  --num-frames 25 \
  --output-dir outputs/sana_wm
```

The default paths target the sibling `Sana/` source checkout and
`SANA-WM_streaming/` model bundle in this WMInference workspace. The upstream
stage-1 config also needs the `gemma-2-2b-it` text encoder; the shipped default
points `--pipeline.stage1-text-encoder-root` at
`../download/SANA-WM_streaming/gemma-2-2b-it` so model downloads stay outside
the repository tree. Override the paths under `--pipeline.*` when using a
different checkout layout.

## WebRTC serving

The `sana_wm.webrtc` package exposes a FlashDreams WebRTC server using the
shared `/request_session`, `/api/webrtc/offer`, and `/healthz` serving helpers.
SANA-WM's upstream streaming API consumes a complete camera trajectory per
call; the adapter keeps one browser session alive and repeatedly samples short
camera horizons from keydown/keyup controls. Hold `W/A/S/D` for movement and
the arrow keys for camera yaw/pitch.

```bash
python -m sana_wm.webrtc.server \
  --host 0.0.0.0 \
  --port 8089 \
  --config-name sana-wm-streaming-1600m-720p \
  --num-frames 25
```

On startup the server runs a loopback WebRTC warmup session
(`--warmup-chunks`, default 3) so torch.compile warmup is absorbed before the
first browser chunk. When WebRTC media cannot connect (e.g. behind an
HTTPS-only reverse proxy), the frontend falls back to HTTP chunk streaming:
chunks are encoded as fragmented H.264 MP4 and appended through Media Source
Extensions for near-continuous playback.

Then open:

- `http://localhost:8089/request_session`
- `http://localhost:8089/healthz`
