#!/usr/bin/env python3
"""Score synthesized TTS manifests using round-trip Kikuyu ASR (CER/WER) + EOS/pacing stats."""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import evaluate
import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")


def norm_kik(text: str, strip_diacritics: bool = False) -> str:
    text = unicodedata.normalize("NFKC", text or "").lower()
    if strip_diacritics:
        text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = PUNCT_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score TTS manifest WAVs with Kikuyu MMS-ASR round-trip CER/WER.")
    parser.add_argument("--manifest", action="append", required=True, type=Path)
    parser.add_argument("--asr-model", default="facebook/mms-1b-all")
    parser.add_argument("--target-lang", default="kik")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--eos-cap-sec", type=float, default=22.5)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    rows: list[dict[str, str]] = []
    seen = set()
    for path in args.manifest:
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = (r["prompt_id"], r["model"])
                if k not in seen:
                    seen.add(k)
                    rows.append(r)

    device = args.device if torch.cuda.is_available() else "cpu"
    if args.asr_model == "facebook/mms-1b-all":
        processor = AutoProcessor.from_pretrained(args.asr_model, target_lang=args.target_lang)
        asr = Wav2Vec2ForCTC.from_pretrained(
            args.asr_model, target_lang=args.target_lang, ignore_mismatched_sizes=True
        ).to(device).eval()
    else:
        processor = AutoProcessor.from_pretrained(args.asr_model)
        asr = Wav2Vec2ForCTC.from_pretrained(args.asr_model).to(device).eval()
    target_sr = processor.feature_extractor.sampling_rate

    cer_metric = evaluate.load("cer")
    wer_metric = evaluate.load("wer")

    by_model: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        wav, sr = sf.read(r["wav"], dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        dur = len(wav) / float(sr) if sr else 0.0
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        if sr != target_sr and wav.size > 0:
            wav_16k = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
        else:
            wav_16k = wav

        with torch.inference_mode():
            inputs = processor(wav_16k, sampling_rate=target_sr, return_tensors="pt")
            logits = asr(inputs.input_values.to(device)).logits
            pred_ids = torch.argmax(logits, dim=-1)
            hyp = processor.batch_decode(pred_ids)[0]

        ref_raw = norm_kik(r["text"], strip_diacritics=True)
        hyp_raw = norm_kik(hyp, strip_diacritics=True)
        cer = cer_metric.compute(predictions=[hyp_raw], references=[ref_raw]) if ref_raw else 1.0
        wer = wer_metric.compute(predictions=[hyp_raw], references=[ref_raw]) if ref_raw else 1.0
        eos_ok = dur < args.eos_cap_sec and dur > 0.4
        cps = len(ref_raw) / max(dur, 0.1)

        by_model[r["model"]].append(
            {
                "prompt_id": r["prompt_id"],
                "ref": ref_raw,
                "hyp": hyp_raw,
                "cer": cer,
                "wer": wer,
                "dur": dur,
                "peak": peak,
                "eos_ok": eos_ok,
                "cps": cps,
            }
        )

    summary = {}
    print(f"\n{'Model':26s} {'CER↓':>7s} {'WER↓':>7s} {'EOS%↑':>7s} {'Ch/s':>6s} {'Dur(s)':>7s}")
    print("-" * 66)
    for model in sorted(by_model):
        items = by_model[model]
        mean_cer = float(np.mean([x["cer"] for x in items]))
        mean_wer = float(np.mean([x["wer"] for x in items]))
        eos_rate = 100.0 * sum(1 for x in items if x["eos_ok"]) / len(items)
        mean_cps = float(np.mean([x["cps"] for x in items]))
        mean_dur = float(np.mean([x["dur"] for x in items]))
        summary[model] = {
            "mean_cer": round(mean_cer, 4),
            "mean_wer": round(mean_wer, 4),
            "eos_rate_pct": round(eos_rate, 1),
            "mean_chars_per_sec": round(mean_cps, 2),
            "mean_dur_sec": round(mean_dur, 2),
            "details": items,
        }
        print(f"{model:26s} {mean_cer:7.4f} {mean_wer:7.4f} {eos_rate:6.1f}% {mean_cps:6.2f} {mean_dur:7.2f}")

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved detailed ASR scoreboard -> {args.output_json}")


if __name__ == "__main__":
    main()
