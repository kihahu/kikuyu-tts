#!/usr/bin/env python3
"""Synthesize our 12 Kikuyu eval prompts from public Hugging Face VITS baselines
(e.g., gateremark/kikuyu-tts-v1, karanjaxyz/kikuyu-tts, Mwau/kikuyu-multispeaker-tts-v2)
and write standard manifest CSVs for head-to-head ASR CER/WER and listening evaluation.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_numbers import normalize_kikuyu_numbers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--speaker-id", type=int, default=-1, help=">=0 for multi-speaker VITS")
    parser.add_argument("--prompts", default="data/eval/kikuyu_prompts.txt")
    parser.add_argument("--output-dir", default="artifacts/tts_eval/local_v2_comparison")
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--normalize-numbers", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [l.strip() for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"Loading {args.repo_id} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.repo_id)
    model = VitsModel.from_pretrained(args.repo_id).to(device).eval()
    sr = int(model.config.sampling_rate)
    num_speakers = int(getattr(model.config, "num_speakers", 1) or 1)
    spk_id = args.speaker_id if args.speaker_id >= 0 else (0 if num_speakers > 1 else None)
    print(f"Loaded {args.repo_id}: sr={sr}, num_speakers={num_speakers}, using speaker_id={spk_id}", flush=True)

    rows = []
    with torch.inference_mode():
        for idx, text in enumerate(prompts, 1):
            pid = f"p{idx:02d}"
            synth_text = normalize_kikuyu_numbers(text) if args.normalize_numbers else text
            # Some VITS tokenizers expect lowercase
            inputs = tok(synth_text.lower(), return_tensors="pt").to(device)
            kwargs = {}
            if spk_id is not None:
                kwargs["speaker_id"] = spk_id
            torch.manual_seed(42 + idx)
            out = model(**inputs, **kwargs)
            wav = out.waveform[0].detach().cpu().float().numpy()
            wav_path = out_dir / f"{pid}_{args.label}.wav"
            sf.write(wav_path, wav, sr)
            dur = len(wav) / float(sr)
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            rows.append(
                {
                    "prompt_id": pid,
                    "model": args.label,
                    "text": text,
                    "wav": str(wav_path),
                    "duration_sec": f"{dur:.2f}",
                    "peak_abs": f"{peak:.4f}",
                }
            )
            print(f"  {args.label} {pid}: {dur:.2f}s peak={peak:.3f}", flush=True)

    manifest_path = Path(args.manifest_out).resolve()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["prompt_id", "model", "text", "wav", "duration_sec", "peak_abs"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
