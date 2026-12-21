#!/usr/bin/env python3
"""Synthesize evaluation prompts from a Qwen3-TTS checkpoint and write a manifest CSV."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_numbers import normalize_kikuyu_numbers


def strip_isolated_edge_clicks(
    wav: np.ndarray,
    sr: int,
    *,
    win_sec: float = 0.02,
    silence_thresh: float = 0.015,
    max_click_sec: float = 0.18,
    min_gap_sec: float = 0.08,
    pad_sec: float = 0.06,
) -> np.ndarray:
    """Remove isolated short click/chime bursts separated by silence at start/end of audio."""
    if wav.size == 0:
        return wav
    win = max(1, int(sr * win_sec))
    n_frames = len(wav) // win
    if n_frames < 10:
        return wav
    peaks = np.array([float(np.max(np.abs(wav[i * win : (i + 1) * win]))) for i in range(n_frames)])
    active = peaks > silence_thresh

    # Find contiguous active segments (start_frame, end_frame)
    segments: list[tuple[int, int]] = []
    i = 0
    while i < n_frames:
        if active[i]:
            j = i
            while j < n_frames and active[j]:
                j += 1
            segments.append((i, j))
            i = j
        else:
            i += 1

    if not segments:
        return wav

    max_click_frames = max(1, int(round(max_click_sec / win_sec)))
    min_gap_frames = max(1, int(round(min_gap_sec / win_sec)))

    # Drop leading short click segments followed by a silence gap
    while len(segments) > 1:
        s0, e0 = segments[0]
        s1, _ = segments[1]
        if (e0 - s0) <= max_click_frames and (s1 - e0) >= min_gap_frames:
            segments.pop(0)
        else:
            break

    # Drop trailing short click segments preceded by a silence gap
    while len(segments) > 1:
        s_last, e_last = segments[-1]
        _, e_prev = segments[-2]
        if (e_last - s_last) <= max_click_frames and (s_last - e_prev) >= min_gap_frames:
            segments.pop()
        else:
            break

    pad = int(sr * pad_sec)
    start_sample = max(0, segments[0][0] * win - pad)
    end_sample = min(len(wav), segments[-1][1] * win + pad)
    out = wav[start_sample:end_sample].copy()

    # Apply gentle 10ms fade-in/out to prevent boundary pops
    fade = min(int(sr * 0.01), len(out) // 4)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[:fade] *= ramp
        out[-fade:] *= ramp[::-1]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize eval prompts from a Qwen3-TTS base checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--prompts", default="data/eval/kikuyu_prompts.txt")
    parser.add_argument("--output-dir", default="artifacts/tts_eval/local_v2_comparison")
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.85)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--normalize-numbers", action="store_true")
    parser.add_argument("--strip-edge-clicks", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = [l.strip() for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]

    tts = Qwen3TTSModel.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=args.device,
    )
    vprompt = tts.create_voice_clone_prompt(ref_audio=args.ref_audio, x_vector_only_mode=True)

    rows = []
    for idx, text in enumerate(prompts, 1):
        pid = f"p{idx:02d}"
        synth_text = normalize_kikuyu_numbers(text) if args.normalize_numbers else text
        torch.manual_seed(args.seed)
        wavs, sr = tts.generate_voice_clone(
            text=synth_text,
            language="Auto",
            voice_clone_prompt=vprompt,
            non_streaming_mode=True,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        wav = np.asarray(wavs[0], dtype=np.float32)
        if args.strip_edge_clicks:
            wav = strip_isolated_edge_clicks(wav, sr)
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
