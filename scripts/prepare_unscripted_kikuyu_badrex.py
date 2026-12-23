#!/usr/bin/env python3
"""Download, filter, and 12Hz-encode clean spontaneous unscripted Kikuyu from badrex/anv_data_ke_kikuyu_merged.

The `badrex/anv_data_ke_kikuyu_merged` repo preserves full UTF-8 Kikuyu diacritics (`ĩ`, `ũ`)
on African Next Voices unscripted spontaneous speech across shards `data/train-00000..00006`
and `data/validation-00000`.

Quality gates to ensure studio-clean timbre + authentic spontaneous Kikuyu intonation:
  - `type == "unscripted"` only (zero overlap with v1/v2 Scripted ANV!)
  - Drops clips with `[noise]`, `[music]`, `[inaudible]`, `[crosstalk]` tags; converts `[Pause]`
    into natural clause commas `, ` so the model learns authentic Kikuyu breath pauses
  - Trimmed duration `2.5 .. 25.0 s`, SNR >= 14 dB, voiced ratio >= 0.35, clean pace `6..24 ch/s`
  - Pure-Kikuyu lexical gate (rejects heavy EN/SW code-switches) + Dahl's Law orthography cleanup
  - Encodes to 24 kHz 12Hz discrete codes (`Qwen3TTSTokenizer`) + saves clean per-speaker ref WAVs
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_orthography import apply_kikuyu_orthography
from prepare_conversational_kikuyu import STRICT_EN_WORDS, STRICT_SW_WORDS, WORD_RE

TARGET_SR = 24000
REF_MAX_SEC = 8.0
BAD_BRACKET_RE = re.compile(r"\[(music|singing|noise|inaudible|crosstalk|unclear|laughter|cough|applause|background)[^\]]*\]", re.IGNORECASE)
PAUSE_TAG_RE = re.compile(r"\s*\[pause\]\s*", re.IGNORECASE)
ANY_BRACKET_RE = re.compile(r"\[[^\]]*\]")

DEFAULT_TRAIN_SHARDS = [f"data/train-{i:05d}-of-00062.parquet" for i in range(7)]
DEFAULT_VAL_SHARDS = ["data/validation-00000-of-00007.parquet"]


def clean_unscripted_text(raw: str) -> tuple[str, str | None]:
    """Return `(cleaned_text, drop_reason_or_none)`."""
    if not raw or not raw.strip():
        return "", "empty_text"
    txt = unicodedata.normalize("NFKC", raw).strip()
    if BAD_BRACKET_RE.search(txt):
        return "", "bad_bracket_tag"
    # Turn annotated [Pause] markers into natural clause commas
    txt = PAUSE_TAG_RE.sub(", ", txt)
    txt = ANY_BRACKET_RE.sub(" ", txt)
    # Clean stray double punctuation around converted pauses
    txt = re.sub(r",\s*,+", ", ", txt)
    txt = re.sub(r"([.?!])\s*,", r"\1", txt)
    txt = re.sub(r"\s+([,.;:?!])", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip(" ,")
    if not txt:
        return "", "empty_after_clean"

    # Check for corrupted '?' diacritic markers (e.g. '?r?mi')
    if re.search(r"[A-Za-zĨĩŨũ]\?[A-Za-zĨĩŨũ]|\?[A-Za-zĨĩŨũ]", txt):
        return "", "corrupted_q_diacritic"

    words = [w.strip("'") for w in WORD_RE.findall(txt.lower()) if w.strip("'")]
    if len(words) < 4:
        return "", "too_few_words"

    # Require authentic Kikuyu diacritics on sentences of >= 8 words
    if len(words) >= 8 and ("ĩ" not in txt.lower() and "ũ" not in txt.lower()):
        return "", "no_kikuyu_diacritics"

    # Strict pure-Kikuyu gate: reject utterances with >= 2 clear English/Swahili words
    non_kik = [w for w in words if w in STRICT_EN_WORDS or w in STRICT_SW_WORDS]
    if len(non_kik) >= 2 or (len(non_kik) / len(words)) > 0.08:
        return "", "code_switched_en_sw"

    txt = apply_kikuyu_orthography(txt)
    if txt[0].islower():
        txt = txt[0].upper() + txt[1:]
    if txt[-1] not in ".?!":
        txt += "."
    return txt, None


def decode_and_filter_audio(
    cell: Any,
    *,
    min_sec: float,
    max_sec: float,
    min_snr_db: float,
) -> tuple[np.ndarray | None, dict[str, float] | None, str | None]:
    if not isinstance(cell, dict):
        return None, None, "no_audio_dict"
    raw_bytes = cell.get("bytes")
    if not raw_bytes:
        return None, None, "no_audio_bytes"
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    except Exception:
        return None, None, "audio_decode_err"
    if wav is None or wav.size == 0:
        return None, None, "empty_audio"
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if not np.all(np.isfinite(wav)):
        return None, None, "non_finite_audio"

    # Clipping check before resampling
    if float(np.mean(np.abs(wav) >= 0.995)) > 0.003:
        return None, None, "clipped_audio"

    if sr != TARGET_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)

    trimmed, (s0, s1) = librosa.effects.trim(wav, top_db=30.0)
    if trimmed.size == 0:
        return None, None, "all_silence"
    pad = int(TARGET_SR * 0.14)
    wav = wav[max(0, s0 - pad) : min(len(wav), s1 + pad)]
    dur = len(wav) / float(TARGET_SR)
    if dur < min_sec:
        return None, None, "too_short"
    if dur > max_sec:
        return None, None, "too_long"

    peak = float(np.max(np.abs(wav)))
    if peak < 0.008:
        return None, None, "too_quiet"
    wav = (wav * (0.72 / peak)).astype(np.float32, copy=False)

    rms = librosa.feature.rms(y=wav, frame_length=512, hop_length=256)[0]
    p10 = float(np.percentile(rms, 10)) + 1e-7
    p90 = float(np.percentile(rms, 90)) + 1e-7
    snr_db = float(20.0 * math.log10(p90 / p10))
    if snr_db < min_snr_db:
        return None, None, "low_snr"

    pause_ratio = float(np.mean(rms < 0.04 * max(float(np.max(rms)), 1e-6)))
    if pause_ratio > 0.60:
        return None, None, "excess_silence"

    return wav, {"duration_sec": round(dur, 3), "snr_db": round(snr_db, 2), "pause_ratio": round(pause_ratio, 3)}, None


def safe_name(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_") or "spk"


def process_shards(
    repo_id: str,
    shards: list[str],
    tokenizer: Any,
    refs_dir: Path,
    speaker_refs: dict[str, tuple[float, Path]],
    out_fh: Any,
    *,
    batch_size: int,
    min_sec: float,
    max_sec: float,
    min_snr_db: float,
    max_hours: float = 0.0,
) -> dict[str, Any]:
    reasons = collections.Counter()
    domains = collections.Counter()
    written = 0
    total_sec = 0.0
    batch_meta: list[dict[str, Any]] = []
    batch_wavs: list[np.ndarray] = []

    def flush() -> int:
        nonlocal batch_meta, batch_wavs
        if not batch_wavs:
            return 0
        with torch.inference_mode():
            enc = tokenizer.encode(batch_wavs, sr=TARGET_SR)
        n = 0
        for code, meta in zip(enc.audio_codes, batch_meta):
            meta["audio_codes"] = code.detach().cpu().tolist()
            out_fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
            n += 1
        batch_meta = []
        batch_wavs = []
        return n

    for shard_name in shards:
        if max_hours > 0 and (total_sec / 3600.0) >= max_hours:
            break
        print(f"Fetching {shard_name}...", flush=True)
        local_pq = hf_hub_download(repo_id, shard_name, repo_type="dataset")
        pf = pq.ParquetFile(local_pq)
        cols = [c for c in ("audio", "audio_id", "type", "recorder_uuid", "domain", "transcription", "audio_duration") if c in pf.schema_arrow.names]

        for rg_idx in tqdm(range(pf.num_row_groups), desc=Path(shard_name).name):
            if max_hours > 0 and (total_sec / 3600.0) >= max_hours:
                break
            rows = pf.read_row_group(rg_idx, columns=cols).to_pylist()
            for row in rows:
                if max_hours > 0 and (total_sec / 3600.0) >= max_hours:
                    break
                if str(row.get("type") or "").lower() != "unscripted":
                    reasons["not_unscripted"] += 1
                    continue
                raw_dur = float(row.get("audio_duration") or 0.0)
                if raw_dur > 0 and (raw_dur < min_sec - 0.5 or raw_dur > max_sec + 4.0):
                    reasons["dur_pre_skip"] += 1
                    continue

                txt, txt_err = clean_unscripted_text(str(row.get("transcription") or ""))
                if txt_err:
                    reasons[txt_err] += 1
                    continue

                wav, astats, aud_err = decode_and_filter_audio(
                    row.get("audio"), min_sec=min_sec, max_sec=max_sec, min_snr_db=min_snr_db
                )
                if aud_err or wav is None or astats is None:
                    reasons[aud_err or "audio_err"] += 1
                    continue

                dur = astats["duration_sec"]
                cps = len(txt) / max(dur, 0.1)
                if cps < 6.0 or cps > 24.0:
                    reasons["bad_pace_ratio"] += 1
                    continue

                spk = f"anv_unscr_{row.get('recorder_uuid') or 'unknown'}"
                dom = str(row.get("domain") or "unspecified").strip()
                # Pick cleanest ~6.5s high-SNR clip per speaker as reference
                ref_score = abs(dur - 6.5) - 0.08 * min(astats["snr_db"], 30.0)
                ref_path = refs_dir / f"{safe_name(spk)}.wav"
                prev = speaker_refs.get(spk)
                if prev is None or ref_score < prev[0]:
                    sf.write(ref_path, wav[: int(TARGET_SR * REF_MAX_SEC)], TARGET_SR, subtype="PCM_16")
                    ref_path.with_suffix(".txt").write_text(txt + "\n", encoding="utf-8")
                    speaker_refs[spk] = (ref_score, ref_path)

                batch_meta.append(
                    {
                        "audio": str(row.get("audio_id") or f"{Path(shard_name).stem}#rg{rg_idx}"),
                        "text": txt,
                        "ref_audio": str(ref_path),
                        "speaker_id": spk,
                        "source": "anv_unscripted",
                        "domain": dom,
                        "duration_sec": dur,
                        "snr_db": astats["snr_db"],
                        "pause_ratio": astats["pause_ratio"],
                        "chars_per_sec": round(cps, 2),
                    }
                )
                batch_wavs.append(wav)
                total_sec += dur
                domains[dom] += 1
                if len(batch_wavs) >= batch_size:
                    written += flush()

    written += flush()
    return {
        "written_rows": written,
        "hours": round(total_sec / 3600.0, 3),
        "domains": dict(domains.most_common(12)),
        "reject_reasons": dict(reasons.most_common(15)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare clean unscripted spontaneous Kikuyu 12Hz codes for Qwen3-TTS v3.")
    parser.add_argument("--repo-id", default="badrex/anv_data_ke_kikuyu_merged")
    parser.add_argument("--tokenizer-path", default="models/Qwen3-TTS-12Hz-1.7B-Base-HF/speech_tokenizer")
    parser.add_argument("--output-dir", default="data/qwen3_tts_kikuyu_unscripted")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--min-sec", type=float, default=2.5)
    parser.add_argument("--max-sec", type=float, default=25.0)
    parser.add_argument("--min-snr-db", type=float, default=14.0)
    parser.add_argument("--max-train-hours", type=float, default=25.0, help="Cap train hours (0 = all matching rows in 7 shards)")
    parser.add_argument("--train-shards", nargs="*", default=DEFAULT_TRAIN_SHARDS)
    parser.add_argument("--val-shards", nargs="*", default=DEFAULT_VAL_SHARDS)
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSTokenizer

    out_dir = Path(args.output_dir).resolve()
    refs_dir = out_dir / "speaker_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Qwen3TTSTokenizer from {args.tokenizer_path} on {args.device}...", flush=True)
    tok = Qwen3TTSTokenizer.from_pretrained(args.tokenizer_path, device_map=args.device)

    speaker_refs: dict[str, tuple[float, Path]] = {}
    train_jsonl = out_dir / "train_with_codes.jsonl"
    val_jsonl = out_dir / "val_with_codes.jsonl"

    with train_jsonl.open("w", encoding="utf-8") as f_tr:
        train_stats = process_shards(
            args.repo_id,
            args.train_shards,
            tok,
            refs_dir,
            speaker_refs,
            f_tr,
            batch_size=args.batch_size,
            min_sec=args.min_sec,
            max_sec=args.max_sec,
            min_snr_db=args.min_snr_db,
            max_hours=args.max_train_hours,
        )

    with val_jsonl.open("w", encoding="utf-8") as f_va:
        val_stats = process_shards(
            args.repo_id,
            args.val_shards,
            tok,
            refs_dir,
            speaker_refs,
            f_va,
            batch_size=args.batch_size,
            min_sec=args.min_sec,
            max_sec=args.max_sec,
            min_snr_db=args.min_snr_db,
            max_hours=3.0,
        )

    summary = {
        "repo_id": args.repo_id,
        "min_sec": args.min_sec,
        "max_sec": args.max_sec,
        "min_snr_db": args.min_snr_db,
        "unique_speakers": len(speaker_refs),
        "train": train_stats,
        "val": val_stats,
        "train_jsonl": str(train_jsonl),
        "val_jsonl": str(val_jsonl),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
