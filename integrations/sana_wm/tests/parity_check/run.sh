#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
WM_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

PYTHON="${PYTHON:-python}"
SANA_REPO="${SANA_REPO:-${WM_ROOT}/Sana}"
STREAMING_ROOT="${STREAMING_ROOT:-${WM_ROOT}/SANA-WM_streaming}"

IMAGE_PATH="${IMAGE_PATH:-${SANA_REPO}/asset/sana_wm/demo_0.png}"
PROMPT_PATH="${PROMPT_PATH:-${SANA_REPO}/asset/sana_wm/demo_0.txt}"
CAMERA_PATH="${CAMERA_PATH:-${SANA_REPO}/asset/sana_wm/demo_0_pose.npy}"
INTRINSICS_PATH="${INTRINSICS_PATH:-${SANA_REPO}/asset/sana_wm/demo_0_intrinsics.npy}"
CONFIG_PATH="${CONFIG_PATH:-${SANA_REPO}/configs/sana_wm/sana_wm_streaming_1600m_720p.yaml}"

NUM_FRAMES="${NUM_FRAMES:-25}"
FPS="${FPS:-16}"
SEED="${SEED:-42}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/bench}"
VENDOR_OUT="${OUTPUT_DIR}/vendor"
NATIVE_OUT="${OUTPUT_DIR}/native"

mkdir -p "${VENDOR_OUT}" "${NATIVE_OUT}"

echo "[sana-wm parity] upstream -> ${VENDOR_OUT}"
(
    cd "${SANA_REPO}"
    "${PYTHON}" -m inference_video_scripts.wm.inference_sana_wm_streaming \
        --image "${IMAGE_PATH}" \
        --prompt "${PROMPT_PATH}" \
        --camera "${CAMERA_PATH}" \
        --intrinsics "${INTRINSICS_PATH}" \
        --config "${CONFIG_PATH}" \
        --streaming_root "${STREAMING_ROOT}" \
        --num_frames "${NUM_FRAMES}" \
        --fps "${FPS}" \
        --seed "${SEED}" \
        --output_dir "${VENDOR_OUT}" \
        --name upstream \
        --benchmark_json "${VENDOR_OUT}/benchmark.json"
)

echo "[sana-wm parity] flashdreams -> ${NATIVE_OUT}"
PYTHONPATH="${REPO_ROOT}/flashdreams:${REPO_ROOT}/integrations/sana_wm:${PYTHONPATH:-}" \
FLASHDREAMS_RUNNER_CONFIGS="sana-wm-streaming-1600m-720p=sana_wm.config:RUNNER_SANA_WM_STREAMING_1600M_720P" \
    "${PYTHON}" -m flashdreams.scripts.cli \
        sana-wm-streaming-1600m-720p \
        --image-path "${IMAGE_PATH}" \
        --prompt-path "${PROMPT_PATH}" \
        --camera-path "${CAMERA_PATH}" \
        --intrinsics-path "${INTRINSICS_PATH}" \
        --num-frames "${NUM_FRAMES}" \
        --fps "${FPS}" \
        --output-dir "${NATIVE_OUT}" \
        --output-name native

echo "[sana-wm parity] summary -> ${OUTPUT_DIR}/bench.md"
"${PYTHON}" "${SCRIPT_DIR}/bench_summary.py" \
    --vendor-dir "${VENDOR_OUT}" \
    --native-dir "${NATIVE_OUT}" \
    --output "${OUTPUT_DIR}/bench.md"

echo "[sana-wm parity] done"
