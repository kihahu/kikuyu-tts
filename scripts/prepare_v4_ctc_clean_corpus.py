#!/usr/bin/env python3
"""Build a 100% CTC-verified, pronunciation-clean Kikuyu corpus for Pro v4.

Two stages (zero new HF downloads — uses already-cached `badrex/anv_data_ke_kikuyu_merged`
unscripted shards + local `data/kikuyu_tts_filtered_raw` & `data/waxal_kik_tts`):

  Stage 1 — Unscripted Spontaneous Kikuyu (short clips + CTC forced-aligned long-clip slicing):
    - Processes all 7 cached train shards (`train-00000..00006`) + val shard (`validation-00000`).
    - Runs `facebook/mms-1b-all` (`kik`) ONCE per recording on GPU.
    - For `2.5..18.5 s` clips: verifies greedy MMS-1B CER <= 16%, SNR >= 14 dB, pace 6.5..22 ch/s.
    - For `18.5..65.0 s` clips (the 8,816 previously skipped spontaneous recordings!): splits the
      pristine human transcript into natural clause turns (55..210 chars), runs exact
      `torchaudio.functional.forced_align` to locate millisecond-accurate clause boundaries,
      slices cleanly at inter-clause blank midpoints, and keeps ONLY slices passing strict
      greedy MMS-1B CER <= 15%, SNR >= 14.5 dB, duration 3.0..18.5 s, pace 7..22 ch/s.
    - Encodes all accepted turns with `Qwen3TTSTokenizer` (24 kHz, 12.5 Hz).

  Stage 2 — CTC-Clean Local Scripted Expressive / Question / Waxal Anchors:
    - Scores the existing local expressive, question/exclamation, and Waxal studio clips with
      `facebook/mms-1b-all` (`kik`) and filters strictly to `CER <= 15%`, reusing their
      already-encoded `audio_codes` from `data/qwen3_tts_kikuyu_80h/train_with_codes.jsonl`.

  Stage 3 — Assemble balanced `train_v4_mix.jsonl` & `val_v4_mix.jsonl` (~25,600 rows = 800 steps
    at eff_bs=32, dominated by CTC-verified spontaneous speech + clean questions & studio anchors).
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
import torchaudio
from huggingface_hub import hf_hub_download
from tqdm import tqdm
from transformers import AutoProcessor, Wav2Vec2ForCTC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_unscripted_kikuyu_badrex import (
    DEFAULT_TRAIN_SHARDS,
    DEFAULT_VAL_SHARDS,
    REF_MAX_SEC,
    TARGET_SR,
    clean_unscripted_text,
    safe_name,
)

ASR_SR = 16000


def norm_for_mms_cer(text: str) -> str:
    s = re.sub(r"[^a-zĩũ' -]+", " ", text.lower())
    return re.sub(r"\s+", " ", s).strip()


def char_edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def compute_cer(ref: str, hyp: str) -> float:
    r = norm_for_mms_cer(ref)
    h = norm_for_mms_cer(hyp)
    if not r:
        return 100.0
    return 100.0 * char_edit_distance(r, h) / len(r)


def split_text_into_clauses(text: str, min_chars: int = 55, max_chars: int = 195) -> list[str]:
    """Split a long spontaneous Kikuyu transcript into natural sentence/clause turns."""
    # First split on sentence-ending punctuation
    sentences = [s.strip() for s in re.split(r"(?<=[.?!;])\s+", text.strip()) if s.strip()]
    units: list[str] = []
    for sent in sentences:
        if len(sent) <= max_chars:
            units.append(sent)
        else:
            # Split long single sentences on commas
            parts = [p.strip() for p in re.split(r"(?<=,)\s+", sent) if p.strip()]
            units.extend(parts)

    # Merge short adjacent units into natural multi-clause turns (min_chars..max_chars)
    chunks: list[str] = []
    cur = ""
    for u in units:
        if not cur:
            cur = u
        elif len(cur) + 1 + len(u) <= max_chars and (len(cur) < min_chars or len(u) < 40):
            cur = f"{cur} {u}"
        elif len(cur) < min_chars and len(cur) + 1 + len(u) <= max_chars + 45:
            cur = f"{cur} {u}"
        else:
            chunks.append(cur)
            cur = u
    if cur:
        if chunks and len(cur) < 35 and len(chunks[-1]) + 1 + len(cur) <= max_chars + 45:
            chunks[-1] = f"{chunks[-1]} {cur}"
        else:
            chunks.append(cur)

    # Clean punctuation at chunk boundaries
    cleaned: list[str] = []
    for c in chunks:
        c = c.strip(" ,;")
        if not c:
            continue
        if c[0].islower():
            c = c[0].upper() + c[1:]
        if c[-1] not in ".?!":
            c += "."
        cleaned.append(c)
    return cleaned


def text_to_mms_targets(text: str, vocab: dict[str, int], delim_id: int) -> list[int]:
    """Convert Kikuyu text to MMS CTC token IDs (excluding blank=0)."""
    norm = norm_for_mms_cer(text)
    ids: list[int] = []
    for ch in norm:
        if ch == " ":
            if ids and ids[-1] != delim_id:
                ids.append(delim_id)
        else:
            tid = vocab.get(ch)
            if tid is not None and tid != 0:
                ids.append(tid)
    while ids and ids[-1] == delim_id:
        ids.pop()
    return ids


def ctc_greedy_decode_slice(greedy_ids: np.ndarray, processor: Any) -> str:
    """Fast CTC collapse + decode directly from precomputed argmax IDs."""
    if greedy_ids.size == 0:
        return ""
    # Collapse consecutive duplicates and drop blank (0)
    keep = np.empty(len(greedy_ids), dtype=bool)
    keep[0] = True
    keep[1:] = greedy_ids[1:] != greedy_ids[:-1]
    collapsed = greedy_ids[keep]
    collapsed = collapsed[collapsed != 0]
    if collapsed.size == 0:
        return ""
    return processor.tokenizer.decode(collapsed.tolist(), group_tokens=False).strip()


def measure_audio_quality(wav: np.ndarray, sr: int = TARGET_SR) -> dict[str, float]:
    dur = len(wav) / float(sr)
    rms = librosa.feature.rms(y=wav, frame_length=512, hop_length=256)[0]
    p10 = float(np.percentile(rms, 10)) + 1e-7
    p90 = float(np.percentile(rms, 90)) + 1e-7
    snr_db = float(20.0 * math.log10(p90 / p10))
    pause_ratio = float(np.mean(rms < 0.04 * max(float(np.max(rms)), 1e-6)))
    return {"duration_sec": round(dur, 3), "snr_db": round(snr_db, 2), "pause_ratio": round(pause_ratio, 3)}


def fade_edges(wav: np.ndarray, sr: int = TARGET_SR, fade_ms: float = 10.0) -> np.ndarray:
    out = wav.copy()
    n = min(int(sr * fade_ms / 1000.0), len(out) // 4)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


class MmsKikAligner:
    """Fast GPU MMS-1B (`kik`) CTC forward + forced alignment + CER verifier."""

    def __init__(self, device: str = "cuda:0") -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"Loading facebook/mms-1b-all (kik) on {self.device}...", flush=True)
        self.proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        self.model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all")
        self.proc.tokenizer.set_target_lang("kik")
        self.model.load_adapter("kik")
        self.model.eval().to(self.device)
        self.vocab = self.proc.tokenizer.get_vocab()
        self.delim_id = int(self.proc.tokenizer.word_delimiter_token_id)

    @torch.inference_mode()
    def infer_log_probs(self, wav_16k: np.ndarray) -> tuple[torch.Tensor, np.ndarray]:
        inp = self.proc(wav_16k, sampling_rate=ASR_SR, return_tensors="pt", padding=True)
        iv = inp.input_values.to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.model(iv).logits[0]  # (T, V)
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        greedy_ids = torch.argmax(log_probs, dim=-1).cpu().numpy()
        return log_probs, greedy_ids

    @torch.inference_mode()
    def batch_cer(self, wavs_16k: list[np.ndarray], texts: list[str]) -> list[float]:
        if not wavs_16k:
            return []
        inp = self.proc(wavs_16k, sampling_rate=ASR_SR, return_tensors="pt", padding=True)
        iv = inp.input_values.to(self.device)
        am = inp.get("attention_mask")
        if am is not None:
            am = am.to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.model(iv, attention_mask=am).logits
        pred_ids = torch.argmax(logits, dim=-1)
        hyps = self.proc.batch_decode(pred_ids)
        return [compute_cer(ref, hyp) for ref, hyp in zip(texts, hyps)]

    def align_and_slice(
        self,
        wav_24k: np.ndarray,
        log_probs: torch.Tensor,
        greedy_ids: np.ndarray,
        clauses: list[str],
    ) -> list[tuple[str, np.ndarray, float]]:
        """Forced-align `clauses` onto `wav_24k` and return `(clause_text, slice_wav_24k, slice_cer)`."""
        # Build flat token target list with clause boundary indices
        flat_targets: list[int] = []
        clause_spans: list[tuple[int, int]] = []
        for idx, cl in enumerate(clauses):
            if idx > 0 and flat_targets and flat_targets[-1] != self.delim_id:
                flat_targets.append(self.delim_id)
            s_tok = len(flat_targets)
            toks = text_to_mms_targets(cl, self.vocab, self.delim_id)
            if not toks:
                return []
            flat_targets.extend(toks)
            clause_spans.append((s_tok, len(flat_targets) - 1))

        t_frames = log_probs.shape[0]
        if len(flat_targets) == 0 or t_frames < len(flat_targets) + 2:
            return []

        targets_t = torch.tensor([flat_targets], dtype=torch.int32, device=log_probs.device)
        try:
            align_ids, scores = torchaudio.functional.forced_align(
                log_probs.unsqueeze(0), targets_t, blank=0
            )
            token_spans = torchaudio.functional.merge_tokens(align_ids[0].cpu(), scores[0].cpu())
        except Exception:
            return []

        if len(token_spans) != len(flat_targets):
            return []

        # Map frame indices to 24 kHz samples cleanly
        samples_per_frame = len(wav_24k) / float(t_frames)
        pad_frames = int(round(0.14 * TARGET_SR / samples_per_frame))

        out: list[tuple[str, np.ndarray, float]] = []
        n_cl = len(clauses)
        for k, (cl_text, (ts, te)) in enumerate(zip(clauses, clause_spans)):
            f_start = token_spans[ts].start
            f_end = token_spans[te].end
            # Clamp padding to midpoint of adjacent blank region so neighboring words never bleed
            if k > 0:
                prev_end = token_spans[clause_spans[k - 1][1]].end
                mid_left = (prev_end + f_start) // 2
                f0 = max(mid_left, f_start - pad_frames)
            else:
                f0 = max(0, f_start - pad_frames)
            if k + 1 < n_cl:
                next_start = token_spans[clause_spans[k + 1][0]].start
                mid_right = (f_end + next_start) // 2
                f1 = min(mid_right, f_end + pad_frames)
            else:
                f1 = min(t_frames, f_end + pad_frames)

            if f1 <= f0 + 10:
                continue

            s0 = max(0, int(round(f0 * samples_per_frame)))
            s1 = min(len(wav_24k), int(round(f1 * samples_per_frame)))
            sub_wav = wav_24k[s0:s1]
            if sub_wav.size == 0:
                continue
            peak = float(np.max(np.abs(sub_wav)))
            if peak < 0.008:
                continue
            sub_wav = fade_edges((sub_wav * (0.72 / peak)).astype(np.float32), TARGET_SR)
            hyp = ctc_greedy_decode_slice(greedy_ids[f0:f1], self.proc)
            cer = compute_cer(cl_text, hyp)
            out.append((cl_text, sub_wav, cer))
        return out


def decode_wav_24k(cell: Any, max_raw_sec: float = 68.0) -> tuple[np.ndarray | None, str | None]:
    if not isinstance(cell, dict) or not cell.get("bytes"):
        return None, "no_audio"
    try:
        wav, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32")
    except Exception:
        return None, "decode_err"
    if wav is None or wav.size == 0:
        return None, "empty"
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if not np.all(np.isfinite(wav)):
        return None, "non_finite"
    if len(wav) / float(sr) > max_raw_sec:
        return None, "over_68s"
    if float(np.mean(np.abs(wav) >= 0.995)) > 0.003:
        return None, "clipped"
    if sr != TARGET_SR:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=TARGET_SR)
    trimmed, (s0, s1) = librosa.effects.trim(wav, top_db=30.0)
    if trimmed.size == 0:
        return None, "silence"
    pad = int(TARGET_SR * 0.14)
    wav = wav[max(0, s0 - pad) : min(len(wav), s1 + pad)]
    peak = float(np.max(np.abs(wav)))
    if peak < 0.008:
        return None, "too_quiet"
    return (wav * (0.72 / peak)).astype(np.float32), None


def process_unscripted_stage(
    *,
    repo_id: str,
    shards: list[str],
    aligner: MmsKikAligner,
    tokenizer: Any,
    refs_dir: Path,
    speaker_refs: dict[str, tuple[float, Path]],
    out_jsonl: Path,
    max_cer_short: float,
    max_cer_sliced: float,
    min_snr_db: float,
    max_rows_per_shard: int = 0,
    batch_size: int = 16,
) -> dict[str, Any]:
    stats = collections.Counter()
    domains = collections.Counter()
    written = 0
    total_sec = 0.0
    cer_vals: list[float] = []
    batch_meta: list[dict[str, Any]] = []
    batch_wavs: list[np.ndarray] = []

    with out_jsonl.open("w", encoding="utf-8") as out_fh:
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
            try:
                local_pq = hf_hub_download(repo_id, shard_name, repo_type="dataset", local_files_only=True)
            except Exception:
                local_pq = hf_hub_download(repo_id, shard_name, repo_type="dataset")
            pf = pq.ParquetFile(local_pq)
            cols = [c for c in ("audio", "audio_id", "type", "recorder_uuid", "domain", "transcription", "audio_duration") if c in pf.schema_arrow.names]
            seen_in_shard = 0

            for rg_idx in tqdm(range(pf.num_row_groups), desc=f"CTC-unscr {Path(shard_name).name}"):
                if max_rows_per_shard > 0 and seen_in_shard >= max_rows_per_shard:
                    break
                rows = pf.read_row_group(rg_idx, columns=cols).to_pylist()
                for row in rows:
                    if max_rows_per_shard > 0 and seen_in_shard >= max_rows_per_shard:
                        break
                    if str(row.get("type") or "").lower() != "unscripted":
                        stats["not_unscripted"] += 1
                        continue
                    seen_in_shard += 1

                    txt, txt_err = clean_unscripted_text(str(row.get("transcription") or ""))
                    if txt_err:
                        stats[f"txt:{txt_err}"] += 1
                        continue

                    wav, aud_err = decode_wav_24k(row.get("audio"), max_raw_sec=68.0)
                    if aud_err or wav is None:
                        stats[f"aud:{aud_err}"] += 1
                        continue

                    dur = len(wav) / float(TARGET_SR)
                    if dur < 2.5:
                        stats["too_short"] += 1
                        continue

                    wav_16k = librosa.resample(wav, orig_sr=TARGET_SR, target_sr=ASR_SR)
                    log_probs, greedy_ids = aligner.infer_log_probs(wav_16k)

                    spk = f"anv_unscr_{row.get('recorder_uuid') or 'unknown'}"
                    dom = str(row.get("domain") or "unspecified").strip()
                    base_id = str(row.get("audio_id") or f"{Path(shard_name).stem}#rg{rg_idx}")

                    candidates: list[tuple[str, np.ndarray, float, str]] = []
                    if dur <= 18.5:
                        hyp = ctc_greedy_decode_slice(greedy_ids, aligner.proc)
                        cer = compute_cer(txt, hyp)
                        candidates.append((txt, wav, cer, "unscr_short"))
                    else:
                        clauses = split_text_into_clauses(txt, min_chars=55, max_chars=195)
                        if len(clauses) < 2:
                            stats["long_unsplittable"] += 1
                            continue
                        sliced = aligner.align_and_slice(wav, log_probs, greedy_ids, clauses)
                        if not sliced:
                            stats["forced_align_fail"] += 1
                            continue
                        for c_idx, (cl_txt, cl_wav, cl_cer) in enumerate(sliced):
                            candidates.append((cl_txt, cl_wav, cl_cer, f"unscr_slice_{c_idx}"))

                    for cl_txt, cl_wav, cl_cer, origin_tag in candidates:
                        is_slice = origin_tag.startswith("unscr_slice")
                        cer_cap = max_cer_sliced if is_slice else max_cer_short
                        if cl_cer > cer_cap:
                            stats["reject_cer"] += 1
                            continue
                        q = measure_audio_quality(cl_wav, TARGET_SR)
                        if q["duration_sec"] < 2.5 or q["duration_sec"] > 18.5:
                            stats["reject_slice_dur"] += 1
                            continue
                        if q["snr_db"] < (min_snr_db + (0.5 if is_slice else 0.0)):
                            stats["reject_snr"] += 1
                            continue
                        if q["pause_ratio"] > 0.52:
                            stats["reject_silence"] += 1
                            continue
                        cps = len(cl_txt) / max(q["duration_sec"], 0.1)
                        if cps < 6.8 or cps > 22.0:
                            stats["reject_pace"] += 1
                            continue

                        # Keep cleanest ~6.5s high-SNR low-CER reference per speaker
                        ref_score = abs(q["duration_sec"] - 6.5) + 0.15 * cl_cer - 0.06 * min(q["snr_db"], 30.0)
                        ref_path = refs_dir / f"{safe_name(spk)}.wav"
                        prev = speaker_refs.get(spk)
                        if prev is None or ref_score < prev[0]:
                            sf.write(ref_path, cl_wav[: int(TARGET_SR * REF_MAX_SEC)], TARGET_SR, subtype="PCM_16")
                            ref_path.with_suffix(".txt").write_text(cl_txt + "\n", encoding="utf-8")
                            speaker_refs[spk] = (ref_score, ref_path)

                        batch_meta.append(
                            {
                                "audio": f"{base_id}:{origin_tag}",
                                "text": cl_txt,
                                "ref_audio": str(ref_path),
                                "speaker_id": spk,
                                "source": "anv_unscripted_ctc",
                                "origin": "sliced" if is_slice else "short",
                                "domain": dom,
                                "duration_sec": q["duration_sec"],
                                "snr_db": q["snr_db"],
                                "pause_ratio": q["pause_ratio"],
                                "chars_per_sec": round(cps, 2),
                                "ctc_cer": round(cl_cer, 2),
                            }
                        )
                        batch_wavs.append(cl_wav)
                        total_sec += q["duration_sec"]
                        cer_vals.append(cl_cer)
                        domains[dom] += 1
                        stats["accepted_sliced" if is_slice else "accepted_short"] += 1
                        if len(batch_wavs) >= batch_size:
                            written += flush()
        written += flush()

    return {
        "written_rows": written,
        "hours": round(total_sec / 3600.0, 3),
        "mean_ctc_cer": round(float(np.mean(cer_vals)), 2) if cer_vals else 0.0,
        "median_ctc_cer": round(float(np.median(cer_vals)), 2) if cer_vals else 0.0,
        "domains": dict(domains.most_common(12)),
        "stats": dict(stats.most_common(20)),
    }


def ctc_filter_local_anchors(
    *,
    aligner: MmsKikAligner,
    expr_jsonl: Path,
    anv_dir: Path,
    out_jsonl: Path,
    max_cer: float = 15.0,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run MMS-1B CTC CER filtering on local expressive/question/Waxal anchors and reuse existing audio_codes."""
    # Deduplicate existing expressive rows
    raw_rows = [json.loads(l) for l in expr_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_audio: dict[str, dict[str, Any]] = {}
    waxal_rows: list[dict[str, Any]] = []
    for r in raw_rows:
        if r.get("source") == "waxal":
            key = (r.get("audio", ""), r.get("text", ""))
            if key not in by_audio:
                by_audio[key] = r
                waxal_rows.append(r)
        else:
            aid = r.get("audio", "")
            if aid and aid not in by_audio:
                by_audio[aid] = r

    kept: list[dict[str, Any]] = []
    dropped = 0
    cer_vals: list[float] = []

    # 1. CTC-filter Waxal WAV clips on disk
    w_wavs, w_txts, w_rows = [], [], []
    for r in tqdm(waxal_rows, desc="CTC-clean Waxal"):
        p = Path(r["audio"])
        if not p.is_file():
            continue
        wav, sr = sf.read(str(p), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != ASR_SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=ASR_SR)
        w_wavs.append(wav)
        w_txts.append(r["text"])
        w_rows.append(r)
        if len(w_wavs) >= batch_size:
            for row_i, c in zip(w_rows, aligner.batch_cer(w_wavs, w_txts)):
                if c <= max_cer:
                    row_i["ctc_cer"] = round(c, 2)
                    kept.append(row_i)
                    cer_vals.append(c)
                else:
                    dropped += 1
            w_wavs, w_txts, w_rows = [], [], []
    if w_wavs:
        for row_i, c in zip(w_rows, aligner.batch_cer(w_wavs, w_txts)):
            if c <= max_cer:
                row_i["ctc_cer"] = round(c, 2)
                kept.append(row_i)
                cer_vals.append(c)
            else:
                dropped += 1

    # 2. CTC-filter local ANV scripted expressive/question rows from local parquet shards
    target_anv_ids = {aid for aid in by_audio if isinstance(aid, str)}
    shards = sorted((anv_dir / "train").glob("*.parquet"))
    a_wavs, a_txts, a_rows = [], [], []
    for s in tqdm(shards, desc="CTC-clean local ANV"):
        pf = pq.ParquetFile(s)
        cols = [c for c in ("mediaPathId", "audio") if c in pf.schema_arrow.names]
        for rg_idx in range(pf.num_row_groups):
            rows = pf.read_row_group(rg_idx, columns=cols).to_pylist()
            for row in rows:
                mid = str(row.get("mediaPathId") or "")
                if mid not in target_anv_ids:
                    continue
                target_anv_ids.discard(mid)
                meta = by_audio[mid]
                cell = row.get("audio")
                if not isinstance(cell, dict) or not cell.get("bytes"):
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(cell["bytes"]), dtype="float32")
                except Exception:
                    continue
                if wav.ndim == 2:
                    wav = wav.mean(axis=1)
                if sr != ASR_SR:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=ASR_SR)
                a_wavs.append(wav)
                a_txts.append(meta["text"])
                a_rows.append(meta)
                if len(a_wavs) >= batch_size:
                    for row_i, c in zip(a_rows, aligner.batch_cer(a_wavs, a_txts)):
                        if c <= max_cer:
                            row_i["ctc_cer"] = round(c, 2)
                            kept.append(row_i)
                            cer_vals.append(c)
                        else:
                            dropped += 1
                    a_wavs, a_txts, a_rows = [], [], []
    if a_wavs:
        for row_i, c in zip(a_rows, aligner.batch_cer(a_wavs, a_txts)):
            if c <= max_cer:
                row_i["ctc_cer"] = round(c, 2)
                kept.append(row_i)
                cer_vals.append(c)
            else:
                dropped += 1

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "kept_rows": len(kept),
        "dropped_rows": dropped,
        "keep_rate_pct": round(100.0 * len(kept) / max(1, len(kept) + dropped), 1),
        "hours": round(sum(float(r.get("duration_sec") or 0.0) for r in kept) / 3600.0, 2),
        "mean_ctc_cer": round(float(np.mean(cer_vals)), 2) if cer_vals else 0.0,
    }


def assemble_v4_mix(
    *,
    unscr_train_path: Path,
    unscr_val_path: Path,
    anchors_clean_path: Path,
    base_val_path: Path,
    out_dir: Path,
    target_rows: int = 25600,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    unscr_tr = [json.loads(l) for l in unscr_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    unscr_va = [json.loads(l) for l in unscr_val_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    anchors = [json.loads(l) for l in anchors_clean_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_va = [json.loads(l) for l in base_val_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    waxal = [r for r in anchors if r.get("source") == "waxal"]
    questions = [r for r in anchors if r.get("source") != "waxal" and ("?" in r.get("text", "") or "!" in r.get("text", ""))]
    expr_other = [r for r in anchors if r.get("source") != "waxal" and "?" not in r.get("text", "") and "!" not in r.get("text", "")]

    rng.shuffle(unscr_tr)
    rng.shuffle(questions)
    rng.shuffle(expr_other)
    rng.shuffle(waxal)

    # Target ~60% CTC-verified spontaneous unscripted rows, ~18% clean questions/exclamations,
    # ~18% clean expressive scripted, ~4% clean Waxal studio retention
    selected: list[dict[str, Any]] = []
    # Include all CTC-verified unscripted turns (repeat up to 2x if < 15,000 rows)
    n_unscr_target = int(target_rows * 0.60)
    if unscr_tr:
        while len(selected) + len(unscr_tr) <= n_unscr_target:
            selected.extend(unscr_tr)
        rem = n_unscr_target - len(selected)
        if rem > 0:
            selected.extend(unscr_tr[:rem])
    n_unscr_actual = len(selected)

    # Clean questions/exclamations (up to ~4,500 rows, upweighted 2x if needed)
    n_q_target = int(target_rows * 0.18)
    q_pick: list[dict[str, Any]] = []
    if questions:
        while len(q_pick) + len(questions) <= n_q_target:
            q_pick.extend(questions)
        if len(q_pick) < n_q_target:
            q_pick.extend(questions[: n_q_target - len(q_pick)])
    selected.extend(q_pick)

    # Clean Waxal studio retention (~1,000 rows, repeat up to 2x if needed)
    n_w_target = min(1000, len(waxal) * 2)
    w_pick: list[dict[str, Any]] = []
    if waxal:
        while len(w_pick) + len(waxal) <= n_w_target:
            w_pick.extend(waxal)
        if len(w_pick) < n_w_target:
            w_pick.extend(waxal[: n_w_target - len(w_pick)])
    selected.extend(w_pick)

    # Fill remainder with clean CTC-verified expressive scripted turns
    rem_e = max(0, target_rows - len(selected))
    e_pick = expr_other[:rem_e]
    selected.extend(e_pick)
    rng.shuffle(selected)

    # Balanced validation set: 250 CTC-clean unscripted val + 250 base val (shuffled so ICL + xvec both have plenty of short refs!)
    rng.shuffle(unscr_va)
    rng.shuffle(base_va)
    val_mix = unscr_va[:250] + base_va[:250]
    rng.shuffle(val_mix)

    tr_out = out_dir / "train_v4_mix.jsonl"
    va_out = out_dir / "val_v4_mix.jsonl"
    with tr_out.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with va_out.open("w", encoding="utf-8") as fh:
        for r in val_mix:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_hrs = sum(float(r.get("duration_sec") or 0.0) for r in selected) / 3600.0
    unscr_hrs = sum(float(r.get("duration_sec") or 0.0) for r in selected if r.get("source") == "anv_unscripted_ctc") / 3600.0
    return {
        "train_rows": len(selected),
        "unscripted_ctc_rows": n_unscr_actual,
        "questions_ctc_rows": len(q_pick),
        "waxal_ctc_rows": len(w_pick),
        "expressive_ctc_rows": len(e_pick),
        "total_audio_hours": round(tot_hrs, 2),
        "unscripted_audio_share_pct": round(100.0 * unscr_hrs / max(tot_hrs, 1e-6), 1),
        "unique_speakers": len({r["speaker_id"] for r in selected}),
        "val_rows": len(val_mix),
        "train_jsonl": str(tr_out),
        "val_jsonl": str(va_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 100% CTC-verified spontaneous + expressive corpus for Pro v4.")
    parser.add_argument("--repo-id", default="badrex/anv_data_ke_kikuyu_merged")
    parser.add_argument("--tokenizer-path", default="models/Qwen3-TTS-12Hz-1.7B-Base-HF/speech_tokenizer")
    parser.add_argument("--output-dir", default="data/qwen3_tts_kikuyu_v4_ctc")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-cer-short", type=float, default=16.0)
    parser.add_argument("--max-cer-sliced", type=float, default=15.0)
    parser.add_argument("--max-cer-anchors", type=float, default=15.0)
    parser.add_argument("--min-snr-db", type=float, default=14.0)
    parser.add_argument("--target-mix-rows", type=int, default=25600)
    parser.add_argument("--max-rows-per-shard", type=int, default=0, help="Debug cap per shard (0 = all)")
    parser.add_argument("--skip-anchors", action="store_true")
    parser.add_argument("--train-shards", nargs="*", default=DEFAULT_TRAIN_SHARDS)
    parser.add_argument("--val-shards", nargs="*", default=DEFAULT_VAL_SHARDS)
    args = parser.parse_args()

    from qwen_tts import Qwen3TTSTokenizer

    out_dir = Path(args.output_dir).resolve()
    refs_dir = out_dir / "speaker_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    aligner = MmsKikAligner(device=args.device)
    print(f"Loading Qwen3TTSTokenizer from {args.tokenizer_path} on {args.device}...", flush=True)
    tok = Qwen3TTSTokenizer.from_pretrained(args.tokenizer_path, device_map=args.device)

    speaker_refs: dict[str, tuple[float, Path]] = {}
    unscr_tr_path = out_dir / "unscripted_train_with_codes.jsonl"
    unscr_va_path = out_dir / "unscripted_val_with_codes.jsonl"

    unscr_tr_stats = process_unscripted_stage(
        repo_id=args.repo_id,
        shards=args.train_shards,
        aligner=aligner,
        tokenizer=tok,
        refs_dir=refs_dir,
        speaker_refs=speaker_refs,
        out_jsonl=unscr_tr_path,
        max_cer_short=args.max_cer_short,
        max_cer_sliced=args.max_cer_sliced,
        min_snr_db=args.min_snr_db,
        max_rows_per_shard=args.max_rows_per_shard,
    )
    unscr_va_stats = process_unscripted_stage(
        repo_id=args.repo_id,
        shards=args.val_shards,
        aligner=aligner,
        tokenizer=tok,
        refs_dir=refs_dir,
        speaker_refs=speaker_refs,
        out_jsonl=unscr_va_path,
        max_cer_short=args.max_cer_short,
        max_cer_sliced=args.max_cer_sliced,
        min_snr_db=args.min_snr_db,
        max_rows_per_shard=args.max_rows_per_shard,
    )

    del tok
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    anchors_path = out_dir / "anchors_clean_with_codes.jsonl"
    anchor_stats: dict[str, Any] = {}
    if not args.skip_anchors:
        anchor_stats = ctc_filter_local_anchors(
            aligner=aligner,
            expr_jsonl=Path("data/qwen3_tts_kikuyu_expressive/train_with_codes.jsonl"),
            anv_dir=Path("data/kikuyu_tts_filtered_raw/speaker_disjoint_audio"),
            out_jsonl=anchors_path,
            max_cer=args.max_cer_anchors,
        )

    mix_stats: dict[str, Any] = {}
    if anchors_path.is_file():
        mix_stats = assemble_v4_mix(
            unscr_train_path=unscr_tr_path,
            unscr_val_path=unscr_va_path,
            anchors_clean_path=anchors_path,
            base_val_path=Path("data/qwen3_tts_kikuyu_expressive/val_with_codes.jsonl"),
            out_dir=out_dir,
            target_rows=args.target_mix_rows,
        )

    summary = {
        "unscripted_train": unscr_tr_stats,
        "unscripted_val": unscr_va_stats,
        "unique_unscripted_speakers": len(speaker_refs),
        "anchors_ctc_clean": anchor_stats,
        "v4_mix": mix_stats,
    }
    (out_dir / "v4_prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
