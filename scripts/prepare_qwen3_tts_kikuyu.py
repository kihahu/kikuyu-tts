#!/usr/bin/env python3
"""Prepare multi-speaker Kikuyu audio + 12Hz discrete codes for Qwen3-TTS SFT.

Combines:
  1. google/WaxalNLP (kik_tts, already extracted under data/waxal_kik_tts/)
  2. karanjaxyz/kikuyu-tts-filtered (speaker_disjoint_audio parquet shards)

Encodes waveforms directly in memory on GPU with Qwen3TTSTokenizer (24 kHz)
and saves one fixed-length 5s reference WAV per speaker plus compact JSONL
training/validation files with `audio_codes`.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from tqdm import tqdm

TARGET_SR = 24000
REF_SEC = 5.0
REF_SAMPLES = int(TARGET_SR * REF_SEC)
MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def preprocess_waveform(
    wav: np.ndarray,
    sr: int,
    *,
    target_sr: int = TARGET_SR,
    trim_top_db: float = 30.0,
    pad_sec: float = 0.12,
    target_peak: float = 0.70,
    min_sec: float = 0.6,
    max_sec: float = 20.0,
) -> np.ndarray | None:
    if wav is None or wav.size == 0:
        return None
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32, copy=False)
    if not np.all(np.isfinite(wav)):
        return None

    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)

    # Trim excess leading/trailing silence while keeping gentle padding
    trimmed, (start, end) = librosa.effects.trim(wav, top_db=trim_top_db)
    if trimmed.size == 0:
        return None
    pad = int(target_sr * pad_sec)
    s0 = max(0, start - pad)
    s1 = min(len(wav), end + pad)
    wav = wav[s0:s1]

    dur = len(wav) / float(target_sr)
    if dur < min_sec or dur > max_sec:
        return None

    peak = float(np.max(np.abs(wav)))
    if peak < 0.005:
        return None
    if peak > 0.0:
        wav = wav * (target_peak / peak)
    return wav.astype(np.float32, copy=False)


def make_fixed_ref(wav: np.ndarray) -> np.ndarray:
    if len(wav) >= REF_SAMPLES:
        return wav[:REF_SAMPLES].copy()
    out = np.zeros(REF_SAMPLES, dtype=np.float32)
    out[: len(wav)] = wav
    return out


def decode_audio_cell(cell: Any) -> tuple[np.ndarray, int] | None:
    if cell is None:
        return None
    if isinstance(cell, dict):
        raw_bytes = cell.get("bytes")
        path = cell.get("path")
        try:
            if raw_bytes:
                data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                return data, sr
            if path and Path(path).is_file():
                data, sr = sf.read(path, dtype="float32")
                return data, sr
        except Exception:
            return None
    return None


def safe_name(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw).strip("_") or "spk"


def encode_and_write_batch(
    tokenizer: Any,
    batch_meta: list[dict[str, Any]],
    batch_wavs: list[np.ndarray],
    out_fh: Any,
) -> int:
    if not batch_wavs:
        return 0
    with torch.inference_mode():
        enc_res = tokenizer.encode(batch_wavs, sr=TARGET_SR)
    written = 0
    for code, meta in zip(enc_res.audio_codes, batch_meta):
        meta["audio_codes"] = code.detach().cpu().tolist()
        out_fh.write(json.dumps(meta, ensure_ascii=False) + "\n")
        written += 1
    return written


def select_ref_for_speaker(
    speaker_refs: dict[str, tuple[float, Path]],
    refs_dir: Path,
    speaker_id: str,
    wav: np.ndarray,
) -> str:
    dur = len(wav) / float(TARGET_SR)
    # Prefer a clip close to 6 seconds (ideal 4..10s clean reference)
    score = abs(dur - 6.0)
    prev = speaker_refs.get(speaker_id)
    ref_path = refs_dir / f"{safe_name(speaker_id)}.wav"
    if prev is None or score < prev[0]:
        sf.write(ref_path, make_fixed_ref(wav), TARGET_SR)
        speaker_refs[speaker_id] = (score, ref_path)
    return str(ref_path)


def process_waxal_filelist(
    filelist_path: Path,
    tokenizer: Any,
    refs_dir: Path,
    speaker_refs: dict[str, tuple[float, Path]],
    out_fh: Any,
    batch_size: int,
    repeat: int = 1,
) -> tuple[int, float]:
    if not filelist_path.is_file():
        return 0, 0.0
    lines = [l.strip() for l in filelist_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    batch_meta: list[dict[str, Any]] = []
    batch_wavs: list[np.ndarray] = []
    total_written = 0
    total_sec = 0.0

    for line in tqdm(lines, desc=f"Waxal {filelist_path.name}"):
        parts = line.split("|")
        wav_path = Path(parts[0])
        text = clean_text(parts[-1])
        if not text or not wav_path.is_file():
            continue
        # Speaker name is prefix of clip filename, e.g. Female_2_0000001.wav -> waxal_Female_2
        stem_parts = wav_path.stem.rsplit("_", 1)
        spk = f"waxal_{stem_parts[0]}" if len(stem_parts) == 2 else f"waxal_{parts[1]}"
        try:
            raw, sr = sf.read(wav_path, dtype="float32")
        except Exception:
            continue
        wav = preprocess_waveform(raw, sr)
        if wav is None:
            continue
        ref_path = select_ref_for_speaker(speaker_refs, refs_dir, spk, wav)
        dur = len(wav) / float(TARGET_SR)
        for rep_idx in range(repeat):
            batch_meta.append(
                {
                    "audio": str(wav_path),
                    "text": text,
                    "ref_audio": ref_path,
                    "speaker_id": spk,
                    "source": "waxal",
                    "duration_sec": round(dur, 3),
                }
            )
            batch_wavs.append(wav)
            if rep_idx == 0:
                total_sec += dur
            if len(batch_wavs) >= batch_size:
                total_written += encode_and_write_batch(tokenizer, batch_meta, batch_wavs, out_fh)
                batch_meta.clear()
                batch_wavs.clear()

    total_written += encode_and_write_batch(tokenizer, batch_meta, batch_wavs, out_fh)
    return total_written, total_sec


def process_parquet_dir(
    parquet_dir: Path,
    tokenizer: Any,
    refs_dir: Path,
    speaker_refs: dict[str, tuple[float, Path]],
    out_fh: Any,
    batch_size: int,
    max_shards: int = 0,
    max_rows: int = 0,
) -> tuple[int, float, int]:
    shards = sorted(parquet_dir.glob("*.parquet"))
    if max_shards > 0:
        shards = shards[:max_shards]
    batch_meta: list[dict[str, Any]] = []
    batch_wavs: list[np.ndarray] = []
    total_written = 0
    total_sec = 0.0
    skipped = 0

    for shard in tqdm(shards, desc=f"ANV {parquet_dir.name}"):
        pf = pq.ParquetFile(shard)
        cols = [c for c in ("audio", "text", "actualSentence", "recorder_uuid", "mediaPathId") if c in pf.schema_arrow.names]
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=cols)
            rows = table.to_pylist()
            for idx, row in enumerate(rows):
                if max_rows > 0 and (total_written + len(batch_wavs)) >= max_rows:
                    break
                text = clean_text(row.get("text") or row.get("actualSentence") or "")
                if not text:
                    skipped += 1
                    continue
                decoded = decode_audio_cell(row.get("audio"))
                if decoded is None:
                    skipped += 1
                    continue
                raw, sr = decoded
                wav = preprocess_waveform(raw, sr)
                if wav is None:
                    skipped += 1
                    continue
                spk = f"anv_{row.get('recorder_uuid') or 'unknown'}"
                ref_path = select_ref_for_speaker(speaker_refs, refs_dir, spk, wav)
                dur = len(wav) / float(TARGET_SR)
                batch_meta.append(
                    {
                        "audio": str(row.get("mediaPathId") or f"{shard.name}#rg{rg_idx}_{idx}"),
                        "text": text,
                        "ref_audio": ref_path,
                        "speaker_id": spk,
                        "source": "kikuyu_tts_filtered",
                        "duration_sec": round(dur, 3),
                    }
                )
                batch_wavs.append(wav)
                total_sec += dur
                if len(batch_wavs) >= batch_size:
                    total_written += encode_and_write_batch(tokenizer, batch_meta, batch_wavs, out_fh)
                    batch_meta.clear()
                    batch_wavs.clear()
            if max_rows > 0 and (total_written + len(batch_wavs)) >= max_rows:
                break
        if max_rows > 0 and (total_written + len(batch_wavs)) >= max_rows:
            break

    total_written += encode_and_write_batch(tokenizer, batch_meta, batch_wavs, out_fh)
    return total_written, total_sec, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Kikuyu 12Hz audio codes for Qwen3-TTS SFT.")
    parser.add_argument(
        "--tokenizer-path",
        default="models/Qwen3-TTS-12Hz-1.7B-Base-HF/speech_tokenizer",
        help="Path or HF repo ID for Qwen3-TTS-Tokenizer-12Hz",
    )
    parser.add_argument("--waxal-dir", default="data/waxal_kik_tts")
    parser.add_argument("--anv-dir", default="data/kikuyu_tts_filtered_raw/speaker_disjoint_audio")
    parser.add_argument("--output-dir", default="data/qwen3_tts_kikuyu")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--waxal-repeat", type=int, default=3, help="Upweight clean studio Waxal clips in train")
    parser.add_argument("--max-anv-train-shards", type=int, default=0, help="0 = all shards")
    parser.add_argument("--max-anv-val-rows", type=int, default=400, help="Cap val rows for fast periodic eval")
    parser.add_argument("--skip-anv", action="store_true")
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSTokenizer

    out_dir = Path(args.output_dir).resolve()
    refs_dir = out_dir / "speaker_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Qwen3TTSTokenizer from {args.tokenizer_path} on {args.device}...")
    tokenizer = Qwen3TTSTokenizer.from_pretrained(args.tokenizer_path, device_map=args.device)

    speaker_refs: dict[str, tuple[float, Path]] = {}
    train_jsonl = out_dir / "train_with_codes.jsonl"
    val_jsonl = out_dir / "val_with_codes.jsonl"

    summary: dict[str, Any] = {
        "tokenizer_path": args.tokenizer_path,
        "target_sr": TARGET_SR,
        "ref_sec": REF_SEC,
        "train": {},
        "val": {},
    }

    with train_jsonl.open("w", encoding="utf-8") as f_train:
        w_n, w_sec = process_waxal_filelist(
            Path(args.waxal_dir) / "filelists/train.txt",
            tokenizer,
            refs_dir,
            speaker_refs,
            f_train,
            args.batch_size,
            repeat=args.waxal_repeat,
        )
        summary["train"]["waxal_rows"] = w_n
        summary["train"]["waxal_unique_hours"] = round(w_sec / 3600.0, 3)

        if not args.skip_anv:
            anv_train_dir = Path(args.anv_dir) / "train"
            if anv_train_dir.is_dir():
                a_n, a_sec, a_skip = process_parquet_dir(
                    anv_train_dir,
                    tokenizer,
                    refs_dir,
                    speaker_refs,
                    f_train,
                    args.batch_size,
                    max_shards=args.max_anv_train_shards,
                )
                summary["train"]["anv_rows"] = a_n
                summary["train"]["anv_hours"] = round(a_sec / 3600.0, 3)
                summary["train"]["anv_skipped"] = a_skip

    with val_jsonl.open("w", encoding="utf-8") as f_val:
        vw_n, vw_sec = process_waxal_filelist(
            Path(args.waxal_dir) / "filelists/dev.txt",
            tokenizer,
            refs_dir,
            speaker_refs,
            f_val,
            args.batch_size,
            repeat=1,
        )
        summary["val"]["waxal_rows"] = vw_n
        summary["val"]["waxal_hours"] = round(vw_sec / 3600.0, 3)

        if not args.skip_anv:
            anv_val_dir = Path(args.anv_dir) / "validation"
            if anv_val_dir.is_dir():
                va_n, va_sec, va_skip = process_parquet_dir(
                    anv_val_dir,
                    tokenizer,
                    refs_dir,
                    speaker_refs,
                    f_val,
                    args.batch_size,
                    max_rows=args.max_anv_val_rows,
                )
                summary["val"]["anv_rows"] = va_n
                summary["val"]["anv_hours"] = round(va_sec / 3600.0, 3)
                summary["val"]["anv_skipped"] = va_skip

    summary["unique_speakers"] = len(speaker_refs)
    summary["train_jsonl"] = str(train_jsonl)
    summary["val_jsonl"] = str(val_jsonl)
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
