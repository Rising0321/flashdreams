# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize SANA-WM upstream-vs-FlashDreams parity outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _first_mp4(path: Path) -> Path | None:
    matches = sorted(path.glob("*.mp4"))
    return matches[0] if matches else None


def _mean_stage_value(stats: Any, key: str) -> float | None:
    if not isinstance(stats, list):
        return None
    values = [
        float(item[key])
        for item in stats
        if isinstance(item, dict) and isinstance(item.get(key), int | float)
    ]
    if not values:
        return None
    return sum(values) / len(values)


def _mp4_delta(native_mp4: Path | None, vendor_mp4: Path | None) -> dict[str, Any] | None:
    if native_mp4 is None or vendor_mp4 is None:
        return None
    try:
        import imageio.v3 as iio  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except Exception as exc:
        return {"error": f"imageio/numpy unavailable: {exc}"}

    native = iio.imread(native_mp4)
    vendor = iio.imread(vendor_mp4)
    if native.shape != vendor.shape:
        return {"error": f"shape mismatch: native={native.shape}, vendor={vendor.shape}"}
    delta = np.abs(native.astype(np.int16) - vendor.astype(np.int16))
    return {
        "mean_abs_uint8": float(delta.mean()),
        "max_abs_uint8": int(delta.max()),
        "num_frames": int(native.shape[0]),
    }


def _format_optional_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vendor-dir", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    vendor_bench = _read_json(args.vendor_dir / "benchmark.json")
    native_stats = _read_json(args.native_dir / "stats_native.json")
    native_mp4 = _first_mp4(args.native_dir)
    vendor_mp4 = _first_mp4(args.vendor_dir)
    delta = _mp4_delta(native_mp4, vendor_mp4)

    lines = [
        "# SANA-WM Parity Summary",
        "",
        "| item | value |",
        "| --- | --- |",
        f"| vendor dir | `{args.vendor_dir}` |",
        f"| native dir | `{args.native_dir}` |",
        f"| vendor mp4 | `{vendor_mp4}` |",
        f"| native mp4 | `{native_mp4}` |",
        f"| native diffuse_ms mean | {_format_optional_ms(_mean_stage_value(native_stats, 'diffuse_ms'))} |",
        f"| native decode_ms mean | {_format_optional_ms(_mean_stage_value(native_stats, 'decode_ms'))} |",
    ]
    if isinstance(vendor_bench, dict):
        for key in ("elapsed_s", "realtime_factor", "actual_num_frames"):
            if key in vendor_bench:
                lines.append(f"| vendor {key} | {vendor_bench[key]} |")
    if delta is not None:
        if "error" in delta:
            lines.append(f"| mp4 delta | {delta['error']} |")
        else:
            lines.extend(
                [
                    f"| mean abs delta | {delta['mean_abs_uint8']:.4f} / 255 |",
                    f"| max abs delta | {delta['max_abs_uint8']} / 255 |",
                    f"| compared frames | {delta['num_frames']} |",
                ]
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
