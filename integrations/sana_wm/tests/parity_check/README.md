<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SANA-WM Parity Check

Manual upstream-vs-FlashDreams parity and perf harness for the streaming
SANA-WM integration.

Run from this directory:

```bash
bash run.sh
```

The script uses the sibling `Sana/` checkout and `SANA-WM_streaming/` model
bundle from this workspace by default. Override paths with environment
variables when running elsewhere:

```bash
SANA_REPO=/path/to/Sana \
STREAMING_ROOT=/path/to/SANA-WM_streaming \
NUM_FRAMES=49 \
bash run.sh
```

Outputs land under `outputs/bench/`:

- `vendor/` contains the upstream `inference_sana_wm_streaming.py` run.
- `native/` contains the `flashdreams-run sana-wm-streaming-1600m-720p` run.
- `bench.md` summarizes wall-clock/per-stage stats and, when `imageio` can
  decode both MP4s, mean/max `|delta|` over decoded uint8 frames.

Use this harness after CPU tests when changing SANA-WM graph, KV, scheduler,
or refiner code. The default native path keeps Stage-1 steady-state CUDA Graph
enabled, while the upstream leg keeps its own allocator/compile defaults.
