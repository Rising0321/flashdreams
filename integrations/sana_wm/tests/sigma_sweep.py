# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare refiner sigma schedules: per-chunk latency + sample frames."""

from __future__ import annotations

import sys

import numpy as np

from sana_wm.webrtc.session import SanaWMInferenceRuntime, SanaWMRuntimeConfig


def main() -> None:
    tag = sys.argv[1]
    sigmas = tuple(float(v) for v in sys.argv[2].split(","))
    num_chunks = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    runtime = SanaWMInferenceRuntime(SanaWMRuntimeConfig(refiner_sigmas=sigmas))
    runtime._initialize_sync()
    runtime._reset_for_new_session_sync(None)

    for chunk_index in range(num_chunks):
        n_out = runtime.peek_output_frame_count()
        frame_states = [frozenset({"w"})] * n_out
        result, pixels = runtime._generate_chunk_payload_sync(frame_states, chunk_index)
        stats = result["stats"]
        print(
            f"[{tag}] chunk {chunk_index}: diffuse={stats['diffuse_ms']:.0f}ms "
            f"decode={stats['decode_ms']:.0f}ms total={stats['total_ms']:.0f}ms",
            flush=True,
        )
        np.save(f"/tmp/sigcmp_{tag}_chunk{chunk_index}_frame0.npy", pixels[0])
    print(f"[{tag}] DONE", flush=True)


if __name__ == "__main__":
    main()
