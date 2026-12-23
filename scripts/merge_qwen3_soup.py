#!/usr/bin/env python3
"""Create a linear weight-averaged Model Soup from Qwen3-TTS checkpoints along the same SFT basin."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def merge_checkpoints(specs: list[tuple[Path, float]], out_dir: Path) -> None:
    total_w = sum(w for _, w in specs)
    if total_w <= 0:
        raise ValueError("Weights must sum to a positive value.")
    norm_specs = [(p, w / total_w) for p, w in specs]

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy config/tokenizer/speech_tokenizer files from the first checkpoint
    src0 = norm_specs[0][0]
    for item in src0.iterdir():
        if item.name == "model.safetensors":
            continue
        dst = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    print(f"Merging {len(norm_specs)} checkpoints -> {out_dir}", flush=True)
    acc: dict[str, torch.Tensor] = {}
    orig_dtypes: dict[str, torch.dtype] = {}

    for idx, (ckpt_dir, weight) in enumerate(norm_specs):
        print(f"  [{idx+1}/{len(norm_specs)}] w={weight:.4f} <- {ckpt_dir}", flush=True)
        sd = load_file(str(ckpt_dir / "model.safetensors"), device="cpu")
        if idx == 0:
            for k, v in sd.items():
                orig_dtypes[k] = v.dtype
                if v.is_floating_point():
                    acc[k] = v.float() * weight
                else:
                    acc[k] = v.clone()
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    acc[k].add_(v.float(), alpha=weight)
        del sd

    merged = {
        k: (v.to(orig_dtypes[k]).contiguous() if v.is_floating_point() else v.contiguous())
        for k, v in acc.items()
    }
    save_file(merged, str(out_dir / "model.safetensors"))
    recipe = {"components": [{"path": str(p), "weight": round(w, 6)} for p, w in norm_specs]}
    (out_dir / "soup_recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    print(f"Saved merged checkpoint -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Linear weight-average Qwen3-TTS checkpoints.")
    parser.add_argument("--component", action="append", required=True, help="Format: PATH:WEIGHT (repeatable)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    specs: list[tuple[Path, float]] = []
    for raw in args.component:
        path_s, w_s = raw.rsplit(":", 1)
        specs.append((Path(path_s).resolve(), float(w_s)))
    merge_checkpoints(specs, Path(args.output_dir).resolve())


if __name__ == "__main__":
    main()
