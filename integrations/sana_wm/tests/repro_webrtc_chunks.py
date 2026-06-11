# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the WebRTC session generation path without networking."""

from __future__ import annotations

import sys
import traceback

import numpy as np

from sana_wm.webrtc.session import SanaWMInferenceRuntime, SanaWMRuntimeConfig


def main() -> None:
    runtime = SanaWMInferenceRuntime(SanaWMRuntimeConfig())
    print("== initialize ==", flush=True)
    runtime._initialize_sync()
    print("== reset_for_new_session ==", flush=True)
    runtime._reset_for_new_session_sync(None)

    num_chunks = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for chunk_index in range(num_chunks):
        n_out = runtime.peek_output_frame_count()
        # Simulate holding W for the entire chunk.
        frame_states = [frozenset({"w"})] * n_out
        print(f"== chunk {chunk_index}: {n_out} frame states ==", flush=True)
        try:
            result, pixels = runtime._generate_chunk_payload_sync(
                frame_states,
                chunk_index,
            )
        except Exception:
            traceback.print_exc()
            print("REPRO: FAILED at chunk", chunk_index, flush=True)
            raise SystemExit(1)
        print(
            f"chunk {chunk_index} ok: pixels={pixels.shape} "
            f"dtype={pixels.dtype} min={pixels.min()} max={pixels.max()} "
            f"mean={pixels.mean():.2f} stats={result}",
            flush=True,
        )
        np.save(f"/tmp/sana_wm_repro_chunk{chunk_index}_frame0.npy", pixels[0])
    print("REPRO: ALL CHUNKS OK", flush=True)


if __name__ == "__main__":
    main()
