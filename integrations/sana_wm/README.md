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

SANA-WM streaming runner plugin for FlashDreams. The integration uses
FlashDreams' `StreamInferencePipeline` / `DiffusionModel` lifecycle for
camera encode -> stage-1 denoise -> refiner/VAE decode, while loading the
published SANA-WM stage-1 DiT, LTX2 refiner, and causal VAE modules from the
sibling SANA checkout/model bundle.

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

## Integration status

- Stage-1 scheduling runs through FlashDreams `DiffusionModel.generate` /
  `finalize`; SANA's upstream sampler is no longer stored in the rollout
  cache.
- Prompt encoding is wired as the transformer's one-shot `context_encoder`
  slot. `initialize_cache(..., release_oneshot_encoders=True)` releases the
  stage-1 Gemma module after cached prompt embeddings are built. Per-step
  camera/ray conditioning stays in the pipeline `encoder`.
- SANA's 10-slot GDN/softmax KV format is managed by `SanaKVCacheManager`.
  It is intentionally not represented as `BlockKVCache`, because the SANA GDN
  state and softmax-concat layouts are different from WAN/Lingbot rolling KV.
  `SanaWMStage1TransformerCache.start()` hoists the per-AR KV/window prep out
  of the graph-captured denoise forward. The active denoise window is copied
  into a reused fixed-storage chunk so graph replay does not capture per-AR
  Python list/tensor replacements.
- Stage-1 uses a FlashDreams-owned `SanaWMStage1DiTNetwork` wrapper around the
  SANA cam-control DiT. `compile_network=True` is enabled by default with
  `compile_network_mode="default"`; use `compile_network_mode` to opt into
  heavier Inductor modes for offline benchmarking.
- Stage-1 denoising uses FlashDreams `CUDAGraphWrapper` by default once the
  SANA KV window reaches steady state. The graph path copies the active
  history window into a dedicated stable-storage KV chunk; the eager
  `finalize_kv_cache(save_kv_cache=True)` path uses a separate scratch chunk
  because upstream SANA attention intentionally writes replacement tensors.
- The LTX2 refiner transformer is compiled by default with
  `torch.compile(mode="max-autotune-no-cudagraphs", dynamic=True)`. The causal
  VAE decoder is left eager to preserve its streaming cache.
- Refiner predict steps use a FlashDreams graph adapter once the recent-history
  prefix window reaches steady state. The adapter copies upstream's dynamic
  per-layer prefix dicts into reused tensor storage and keeps capture-KV /
  history update forwards eager because those hooks intentionally write new
  block K/V. The decoder passes a FlashDreams proxy/wrapper to the upstream
  chunk runner, so the upstream refiner instance is not monkey-patched.

Then open:

- `http://localhost:8089/request_session`
- `http://localhost:8089/healthz`
