#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx>=0.30", "numpy>=2.0", "safetensors>=0.4"]
# ///
"""Quantize a bf16 PEFT LoRA adapter safetensors to MLX affine 8-bit.

Each BF16 `...lora_A.weight` / `...lora_B.weight` tensor becomes a packed U32
weight beside its `...scales` / `...biases` BF16 tensors (group 64 when the
last dim divides by 64, else 32). The server dequantizes this layout at load.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

DTYPES = {"BF16": np.uint16, "U32": np.uint32, "F32": np.float32, "F16": np.float16}


def read_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n)), 8 + n


def to_f32(raw: bytes, dtype: str) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=DTYPES[dtype])
    if dtype == "BF16":
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path, nargs="?", default=Path("adapter_model.safetensors"),
                    help="bf16 adapter safetensors (default: adapter_model.safetensors)")
    ap.add_argument("dst", type=Path, nargs="?", default=Path("8bit/adapter_model.safetensors"),
                    help="output path (default: 8bit/adapter_model.safetensors)")
    args = ap.parse_args()
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    hdr, off = read_header(args.src)
    with open(args.src, "rb") as fh:
        fh.seek(off)
        data = fh.read()
    out = {}
    total_in = 0
    for key, meta in hdr.items():
        if key == "__metadata__":
            continue
        if not key.endswith(".weight"):
            sys.exit(f"unexpected tensor key {key}")
        if meta["dtype"] != "BF16":
            sys.exit(f"expected BF16 tensor, got {meta['dtype']} for {key}")
        s, e = meta["data_offsets"]
        raw = data[s:e]
        total_in += len(raw)
        vals = to_f32(raw, "BF16").reshape(meta["shape"])
        last = meta["shape"][-1]
        if last % 64 == 0:
            g = 64
        elif last % 32 == 0:
            g = 32
        else:
            sys.exit(f"last dim {last} of {key} is not divisible by 32")
        q, scales, biases = mx.quantize(mx.array(vals), group_size=g, bits=8, mode="affine")
        mx.eval(q, scales, biases)
        base = key[: -len(".weight")]
        out[key] = q
        out[base + ".scales"] = scales.astype(mx.bfloat16)
        out[base + ".biases"] = biases.astype(mx.bfloat16)
    mx.save_safetensors(str(args.dst), out, metadata={"format": "mlx-affine-8bit", "source": args.src.name})
    print(json.dumps({"input_bytes": total_in, "output_bytes": args.dst.stat().st_size, "tensors": len(out)}))


if __name__ == "__main__":
    main()
