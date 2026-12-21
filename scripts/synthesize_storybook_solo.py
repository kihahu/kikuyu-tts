#!/usr/bin/env python3
"""Synthesize a solo-narrator Kikuyu storybook using Qwen3-TTS-1.7B + waxal_Male_1_clean."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_qwen3_checkpoint import strip_isolated_edge_clicks
from kikuyu_numbers import normalize_kikuyu_numbers


def split_for_tts(text: str, max_chars: int = 155) -> list[str]:
    """Split long passages cleanly on sentence boundaries (<= max_chars)."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = [s.strip() for s in re.split(r"(?<=[.?!;])\s+", text) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        if len(s) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            # Split long single sentence on comma boundary near middle
            parts = [p.strip() for p in re.split(r"(?<=,)\s+", s) if p.strip()]
            sub = ""
            for p in parts:
                if sub and len(sub) + 1 + len(p) > max_chars:
                    chunks.append(sub)
                    sub = p
                else:
                    sub = f"{sub} {p}".strip() if sub else p
            if sub:
                chunks.append(sub)
            continue
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip() if cur else s
    if cur:
        chunks.append(cur)
    return chunks or [text]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--tts-checkpoint", default="artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_80h_v1/checkpoint-step-1000")
    parser.add_argument("--ref-audio", default="data/qwen3_tts_kikuyu_80h/speaker_refs/waxal_Male_1_clean.wav")
    parser.add_argument("--voice-tag", default="waxal_Male_1_clean")
    parser.add_argument("--output-dir", default="artifacts/tts_eval/local_v2_comparison")
    parser.add_argument("--clips-subdir", default="lion_mouse_clips")
    parser.add_argument("--clip-prefix", default="lion_mouse")
    parser.add_argument("--out-storybook-json", required=True)
    parser.add_argument("--out-full-wav", required=True)
    parser.add_argument("--title-kik", default="", help="Spoken Kikuyu story title read over the opening title card (e.g. 'Rũgano rwa Mũrũthi na Mbĩa.')")
    parser.add_argument("--max-chars", type=int, default=155)
    parser.add_argument("--target-rms", type=float, default=0.125)
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSModel

    items = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir).resolve()
    clips_dir = out_dir / args.clips_subdir
    clips_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tts = Qwen3TTSModel.from_pretrained(
        args.tts_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
    )
    vprompt = tts.create_voice_clone_prompt(ref_audio=args.ref_audio, x_vector_only_mode=True)

    full_parts: list[np.ndarray] = []
    sample_rate = 24000
    prev_speaker = None

    # Always synthesize spoken Kikuyu story title intro when provided
    if args.title_kik.strip():
        title_text = normalize_kikuyu_numbers(args.title_kik.strip())
        torch.manual_seed(7)
        wavs, sr = tts.generate_voice_clone(
            text=title_text,
            language="Auto",
            voice_clone_prompt=vprompt,
            non_streaming_mode=True,
            max_new_tokens=160,
            temperature=0.65,
            top_p=0.85,
            repetition_penalty=1.08,
        )
        sample_rate = sr
        tw = strip_isolated_edge_clicks(np.asarray(wavs[0], dtype=np.float32), sr)
        rms = float(np.sqrt(np.mean(tw**2))) if tw.size else 0.0
        if rms > 0.005:
            tw = np.clip(tw * (args.target_rms / rms), -0.88, 0.88)
        title_path = clips_dir / "title_intro.wav"
        sf.write(title_path, tw, sample_rate)
        print(f"  [TITLE] {title_text} -> {len(tw)/sample_rate:.2f}s ({title_path.name})", flush=True)
        full_parts.append(tw)
        full_parts.append(np.zeros(int(sample_rate * 0.75), dtype=np.float32))

    for item in items:
        spk = item["speaker"]
        text = normalize_kikuyu_numbers(item["kik"])
        sub_chunks = split_for_tts(text, max_chars=args.max_chars)
        sub_wavs: list[np.ndarray] = []

        for sub_idx, sub_text in enumerate(sub_chunks):
            best_wav, best_cps = None, -1.0
            for attempt in range(4):
                torch.manual_seed(42 + int(item["id"]) * 10 + sub_idx + attempt * 101)
                wavs, sr = tts.generate_voice_clone(
                    text=sub_text,
                    language="Auto",
                    voice_clone_prompt=vprompt,
                    non_streaming_mode=True,
                    max_new_tokens=260,
                    temperature=0.65,
                    top_p=0.85,
                    repetition_penalty=1.08,
                )
                sample_rate = sr
                cand = strip_isolated_edge_clicks(np.asarray(wavs[0], dtype=np.float32), sr)
                dur_c = len(cand) / float(sr)
                cps_c = len(sub_text) / max(dur_c, 0.1)
                if (10.5 <= cps_c <= 20.0 and dur_c < 18.0) or len(sub_text) < 25:
                    best_wav = cand
                    best_cps = cps_c
                    break
                if best_wav is None or abs(cps_c - 13.5) < abs(best_cps - 13.5):
                    best_wav, best_cps = cand, cps_c
            sub_wav = best_wav if best_wav is not None else np.zeros(0, dtype=np.float32)
            rms = float(np.sqrt(np.mean(sub_wav**2))) if sub_wav.size else 0.0
            if rms > 0.005:
                sub_wav = np.clip(sub_wav * (args.target_rms / rms), -0.88, 0.88)
            if sub_wavs:
                sub_wavs.append(np.zeros(int(sample_rate * 0.24), dtype=np.float32))
            sub_wavs.append(sub_wav)

        wav = np.concatenate(sub_wavs) if sub_wavs else np.zeros(0, dtype=np.float32)
        rms = float(np.sqrt(np.mean(wav**2))) if wav.size else 0.0
        if rms > 0.005:
            wav = np.clip(wav * (args.target_rms / rms), -0.88, 0.88)

        clip_name = f"{args.clip_prefix}_{int(item['id']):02d}_{spk.lower()}.wav"
        clip_path = clips_dir / clip_name
        sf.write(clip_path, wav, sample_rate)
        dur = len(wav) / float(sample_rate)
        item["voice"] = args.voice_tag
        item["wav_rel"] = f"{args.clips_subdir}/{clip_name}"
        item["duration_sec"] = round(dur, 2)
        print(
            f"  [{item['id']:02d}] {spk:8s} ({len(sub_chunks)} chunk(s), {len(text)} chars) -> {dur:.2f}s (cps={len(text)/max(dur,0.1):.1f})",
            flush=True,
        )

        if full_parts:
            gap_sec = 0.65 if spk != prev_speaker else 0.40
            full_parts.append(np.zeros(int(sample_rate * gap_sec), dtype=np.float32))
        full_parts.append(wav)
        prev_speaker = spk

    full_audio = np.concatenate(full_parts) if full_parts else np.zeros(0, dtype=np.float32)
    full_wav_path = Path(args.out_full_wav).resolve()
    full_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(full_wav_path, full_audio, sample_rate)
    total_dur = len(full_audio) / float(sample_rate)

    out_json_path = Path(args.out_storybook_json).resolve()
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote storybook JSON -> {out_json_path}", flush=True)
    print(f"Wrote full WAV -> {full_wav_path} ({total_dur:.2f}s / {total_dur/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
