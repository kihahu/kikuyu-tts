#!/usr/bin/env python3
"""Evaluate Kikuyu TTS intonation & prosody (F0 span, question contour, cadence) in x-vector & ICL modes."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_qwen3_checkpoint import strip_isolated_edge_clicks
from kikuyu_numbers import normalize_kikuyu_numbers
from kikuyu_orthography import apply_kikuyu_orthography
from prepare_conversational_kikuyu import measure_turn_prosody


def classify_prompt_type(text: str) -> str:
    t = text.strip()
    if t.endswith("?") or "?" in t:
        return "question"
    if t.endswith("!") or "!" in t:
        return "exclamation"
    if "," in t or ";" in t:
        return "multi_clause"
    return "statement"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Kikuyu intonation/prosody for Qwen3-TTS checkpoints.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ref-audio", required=True)
    parser.add_argument("--ref-text", default="", help="Reference transcript (required to run ICL mode)")
    parser.add_argument("--mode", choices=["xvec", "icl", "both"], default="both")
    parser.add_argument("--label", required=True)
    parser.add_argument("--prompts", default="data/eval/kikuyu_conversational_prompts.txt")
    parser.add_argument("--output-dir", default="artifacts/tts_eval/prosody_v2")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--temperature", type=float, default=0.82)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--max-new-tokens", type=int, default=320)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve() / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = [l.strip() for l in Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
    ref_text = args.ref_text.strip()
    if not ref_text:
        sidecar = Path(args.ref_audio).with_suffix(".txt")
        if sidecar.is_file():
            ref_text = sidecar.read_text(encoding="utf-8").strip()

    modes = ["xvec", "icl"] if args.mode == "both" else [args.mode]
    if "icl" in modes and not ref_text:
        print("[warn] No --ref-text (or .txt sidecar) found; skipping ICL mode and running xvec only.", flush=True)
        modes = ["xvec"]

    tts = Qwen3TTSModel.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=args.device,
    )

    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"label": args.label, "checkpoint": args.checkpoint, "ref_audio": args.ref_audio, "modes": {}}

    for mode in modes:
        is_xvec = mode == "xvec"
        vprompt = tts.create_voice_clone_prompt(
            ref_audio=args.ref_audio,
            ref_text=None if is_xvec else ref_text,
            x_vector_only_mode=is_xvec,
        )
        mode_rows = []
        print(f"\n=== {args.label} [{mode.upper()}] (temp={args.temperature}, top_p={args.top_p}) ===", flush=True)
        print(f"{'ID':4s} | {'Type':12s} | {'Dur':>5s} | {'Ch/s':>5s} | {'Span(st)':>8s} | {'Std(st)':>7s} | {'EndΔ(st)':>8s} | {'Pause%':>6s}")
        print("-" * 76)

        for idx, raw_text in enumerate(prompts, 1):
            pid = f"c{idx:02d}"
            ptype = classify_prompt_type(raw_text)
            synth_text = normalize_kikuyu_numbers(apply_kikuyu_orthography(raw_text))
            torch.manual_seed(args.seed + idx)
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
            wav = strip_isolated_edge_clicks(np.asarray(wavs[0], dtype=np.float32), sr)
            wav_path = out_dir / f"{pid}_{mode}.wav"
            sf.write(wav_path, wav, sr, subtype="PCM_16")
            pros = measure_turn_prosody(wav, sr)
            cps = len(synth_text) / max(pros.duration_sec, 0.1)
            row = {
                "prompt_id": pid,
                "mode": mode,
                "prompt_type": ptype,
                "text": raw_text,
                "wav": str(wav_path),
                "duration_sec": pros.duration_sec,
                "chars_per_sec": round(cps, 2),
                "f0_median_hz": pros.f0_median_hz,
                "f0_span_p10_p90_st": pros.f0_p10_p90_st,
                "f0_std_st": pros.f0_std_st,
                "f0_end_delta_st": pros.f0_end_delta_st,
                "pause_pct": round(pros.pause_ratio * 100.0, 1),
                "rms_dyn_range_db": pros.rms_dyn_range_db,
            }
            mode_rows.append(row)
            all_rows.append(row)
            print(
                f"{pid:4s} | {ptype:12s} | {pros.duration_sec:5.2f} | {cps:5.1f} | "
                f"{pros.f0_p10_p90_st:8.2f} | {pros.f0_std_st:7.2f} | {pros.f0_end_delta_st:+8.2f} | {pros.pause_ratio*100:6.1f}",
                flush=True,
            )

        q_ends = [r["f0_end_delta_st"] for r in mode_rows if r["prompt_type"] == "question"]
        s_ends = [r["f0_end_delta_st"] for r in mode_rows if r["prompt_type"] in ("statement", "multi_clause")]
        summary["modes"][mode] = {
            "mean_f0_span_st": round(float(np.mean([r["f0_span_p10_p90_st"] for r in mode_rows])), 2),
            "mean_f0_std_st": round(float(np.mean([r["f0_std_st"] for r in mode_rows])), 2),
            "mean_question_end_delta_st": round(float(np.mean(q_ends)), 2) if q_ends else 0.0,
            "mean_statement_end_delta_st": round(float(np.mean(s_ends)), 2) if s_ends else 0.0,
            "question_vs_statement_contrast_st": round(float(np.mean(q_ends) - np.mean(s_ends)), 2) if (q_ends and s_ends) else 0.0,
            "mean_chars_per_sec": round(float(np.mean([r["chars_per_sec"] for r in mode_rows])), 2),
        }

    csv_path = out_dir / "prosody_eval.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (out_dir / "prosody_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSummary:", json.dumps(summary, indent=2), flush=True)
    print(f"Saved WAVs + metrics -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
