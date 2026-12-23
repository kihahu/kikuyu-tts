#!/usr/bin/env python3
"""Synthesize a solo-narrator Kikuyu storybook using Pro Qwen3-TTS-1.7B + MMS-1B Best-of-N reranking."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_qwen3_checkpoint import strip_isolated_edge_clicks
from kikuyu_numbers import normalize_kikuyu_numbers
from kikuyu_orthography import apply_kikuyu_orthography, apply_tts_pronunciation_hints, audit_kikuyu_text

ASR_SR = 16000


def _norm_kik_asr(text: str) -> str:
    s = re.sub(r"[^a-zĩũ' -]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def _edit_dist(a: list[Any] | str, b: list[Any] | str) -> int:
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


def compute_wer_cer(ref: str, hyp: str) -> tuple[float, float]:
    r, h = _norm_kik_asr(ref), _norm_kik_asr(hyp)
    rw, hw = r.split(), h.split()
    wer = 100.0 * _edit_dist(rw, hw) / max(1, len(rw))
    cer = 100.0 * _edit_dist(r, h) / max(1, len(r))
    return round(wer, 2), round(cer, 2)


class MmsAsrReranker:
    """Fast GPU round-trip MMS-1B (`kik`) ASR scorer for Best-of-N pronunciation reranking."""

    def __init__(self, device: str = "cuda:0") -> None:
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"Loading MMS-1B (kik) ASR reranker on {self.device}...", flush=True)
        self.proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        self.model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all")
        self.proc.tokenizer.set_target_lang("kik")
        self.model.load_adapter("kik")
        self.model.eval().to(self.device)

    @torch.inference_mode()
    def score_candidate(self, wav: np.ndarray, sr: int, ref_text: str) -> tuple[float, float, str]:
        if wav.size == 0:
            return 100.0, 100.0, ""
        w16 = librosa.resample(wav, orig_sr=sr, target_sr=ASR_SR) if sr != ASR_SR else wav
        inp = self.proc(w16, sampling_rate=ASR_SR, return_tensors="pt", padding=True)
        iv = inp.input_values.to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.model(iv).logits
        hyp = self.proc.batch_decode(torch.argmax(logits, dim=-1))[0].strip()
        wer, cer = compute_wer_cer(ref_text, hyp)
        return wer, cer, hyp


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


def pace_penalty(cps: float, dur: float) -> float:
    pen = 0.0
    if dur >= 17.5:
        pen += 30.0
    if cps < 11.0:
        pen += 3.0 * (11.0 - cps)
    elif cps > 17.5:
        pen += 3.0 * (cps - 17.5)
    return pen


def synthesize_best_chunk(
    tts: Any,
    vprompt: Any,
    sub_text: str,
    *,
    base_seed: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    best_of_n: int,
    reranker: MmsAsrReranker | None,
    cer_early_stop: float,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Generate up to `best_of_n` takes and pick the highest-accuracy, best-paced take."""
    best_wav: np.ndarray | None = None
    best_sr = 24000
    best_score = float("inf")
    best_info: dict[str, Any] = {"cer": None, "wer": None, "hyp": "", "attempts": 0}

    n_tries = max(1, best_of_n)
    for attempt in range(n_tries):
        torch.manual_seed(base_seed + attempt * 101)
        wavs, sr = tts.generate_voice_clone(
            text=sub_text,
            language="Auto",
            voice_clone_prompt=vprompt,
            non_streaming_mode=True,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        best_sr = sr
        cand = strip_isolated_edge_clicks(np.asarray(wavs[0], dtype=np.float32), sr)
        dur_c = len(cand) / float(sr)
        cps_c = len(sub_text) / max(dur_c, 0.1)
        p_pen = pace_penalty(cps_c, dur_c)

        if reranker is not None:
            wer, cer, hyp = reranker.score_candidate(cand, sr, sub_text)
            score = cer + 0.25 * wer + p_pen
            if score < best_score:
                best_score = score
                best_wav = cand
                best_info = {"cer": cer, "wer": wer, "hyp": hyp, "attempts": attempt + 1, "cps": round(cps_c, 2)}
            else:
                best_info["attempts"] = attempt + 1
            # Early stop when pronunciation & pace are already spotless
            if cer <= cer_early_stop and p_pen == 0.0:
                break
        else:
            score = abs(cps_c - 13.5) + p_pen
            if score < best_score:
                best_score = score
                best_wav = cand
                best_info = {"cer": None, "wer": None, "hyp": "", "attempts": attempt + 1, "cps": round(cps_c, 2)}
            if (10.5 <= cps_c <= 20.0 and dur_c < 18.0) or len(sub_text) < 25:
                break

    return (best_wav if best_wav is not None else np.zeros(0, dtype=np.float32)), best_sr, best_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", required=True)
    # Private Pro content checkpoint (CTC-cleaned Pro v4 + v3 soup — not for public HF release)
    parser.add_argument(
        "--tts-checkpoint",
        default="artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_pro_v4_soup_v3_v4",
    )
    parser.add_argument("--ref-audio", default="data/qwen3_tts_kikuyu_80h/speaker_refs/waxal_Male_1_clean.wav")
    parser.add_argument("--ref-text", default="", help="Optional reference transcript to enable ICL mode")
    parser.add_argument("--icl-mode", action="store_true", help="Use ICL voice cloning (requires --ref-text or .txt sidecar)")
    parser.add_argument("--voice-tag", default="waxal_Male_1_clean")
    parser.add_argument("--output-dir", default="artifacts/tts_eval/local_v2_comparison")
    parser.add_argument("--clips-subdir", default="lion_mouse_clips")
    parser.add_argument("--clip-prefix", default="lion_mouse")
    parser.add_argument("--out-storybook-json", required=True)
    parser.add_argument("--out-full-wav", required=True)
    parser.add_argument("--title-kik", default="", help="Spoken Kikuyu story title read over the opening title card")
    parser.add_argument("--max-chars", type=int, default=155)
    parser.add_argument("--target-rms", type=float, default=0.125)
    parser.add_argument("--temperature", type=float, default=0.72)
    parser.add_argument("--top-p", type=float, default=0.88)
    parser.add_argument("--repetition-penalty", type=float, default=1.06)
    parser.add_argument("--asr-rerank", action=argparse.BooleanOptionalAction, default=True, help="Score Best-of-N takes with MMS-1B (kik) CTC to eliminate mispronounced words")
    parser.add_argument("--best-of-n", type=int, default=4, help="Candidate takes per chunk for ASR reranking")
    parser.add_argument("--asr-cer-early-stop", type=float, default=4.0, help="Stop early when a candidate hits <= this CER%% with clean pace")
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

    ref_text = args.ref_text.strip()
    if args.icl_mode and not ref_text:
        sidecar = Path(args.ref_audio).with_suffix(".txt")
        if sidecar.is_file():
            ref_text = sidecar.read_text(encoding="utf-8").strip()
    use_icl = bool(args.icl_mode and ref_text)
    vprompt = tts.create_voice_clone_prompt(
        ref_audio=args.ref_audio,
        ref_text=ref_text if use_icl else None,
        x_vector_only_mode=not use_icl,
    )

    reranker = MmsAsrReranker(device=device) if args.asr_rerank else None

    full_parts: list[np.ndarray] = []
    sample_rate = 24000
    prev_speaker = None

    if args.title_kik.strip():
        title_text = normalize_kikuyu_numbers(apply_kikuyu_orthography(args.title_kik.strip()))
        tw, sr, tinfo = synthesize_best_chunk(
            tts,
            vprompt,
            title_text,
            base_seed=7,
            max_new_tokens=160,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            best_of_n=args.best_of_n,
            reranker=reranker,
            cer_early_stop=args.asr_cer_early_stop,
        )
        sample_rate = sr
        rms = float(np.sqrt(np.mean(tw**2))) if tw.size else 0.0
        if rms > 0.005:
            tw = np.clip(tw * (args.target_rms / rms), -0.88, 0.88)
        title_path = clips_dir / "title_intro.wav"
        sf.write(title_path, tw, sample_rate)
        cer_s = f" CER={tinfo['cer']:.1f}% ({tinfo['attempts']} tries)" if tinfo["cer"] is not None else ""
        print(f"  [TITLE] {title_text} -> {len(tw)/sample_rate:.2f}s{cer_s} ({title_path.name})", flush=True)
        full_parts.append(tw)
        full_parts.append(np.zeros(int(sample_rate * 0.75), dtype=np.float32))

    scene_cers: list[float] = []
    scene_wers: list[float] = []

    for item in items:
        spk = item["speaker"]
        for w in audit_kikuyu_text(item["kik"]):
            print(f"  [ORTHO-AUDIT scene {item['id']:02d}] {w}", flush=True)
        item["kik"] = apply_kikuyu_orthography(item["kik"])
        text = normalize_kikuyu_numbers(apply_tts_pronunciation_hints(item["kik"]))
        sub_chunks = split_for_tts(text, max_chars=args.max_chars)
        sub_wavs: list[np.ndarray] = []
        chunk_cers: list[float] = []
        chunk_wers: list[float] = []
        chunk_hyps: list[str] = []
        total_tries = 0

        for sub_idx, sub_text in enumerate(sub_chunks):
            sub_wav, sr, cinfo = synthesize_best_chunk(
                tts,
                vprompt,
                sub_text,
                base_seed=42 + int(item["id"]) * 10 + sub_idx,
                max_new_tokens=260,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                best_of_n=args.best_of_n,
                reranker=reranker,
                cer_early_stop=args.asr_cer_early_stop,
            )
            sample_rate = sr
            total_tries += int(cinfo.get("attempts") or 1)
            if cinfo["cer"] is not None:
                chunk_cers.append(float(cinfo["cer"]))
                chunk_wers.append(float(cinfo["wer"]))
                chunk_hyps.append(str(cinfo["hyp"]))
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
        if chunk_cers:
            mean_cer = round(float(np.mean(chunk_cers)), 2)
            mean_wer = round(float(np.mean(chunk_wers)), 2)
            item["asr_cer"] = mean_cer
            item["asr_wer"] = mean_wer
            item["asr_hyp"] = " ".join(chunk_hyps)
            item["candidates_tried"] = total_tries
            scene_cers.append(mean_cer)
            scene_wers.append(mean_wer)
            cer_msg = f" | CER={mean_cer:.1f}% WER={mean_wer:.1f}% ({total_tries} tries)"
        else:
            cer_msg = ""

        print(
            f"  [{item['id']:02d}] {spk:8s} ({len(sub_chunks)} chunk(s), {len(text)} chars) -> {dur:.2f}s (cps={len(text)/max(dur,0.1):.1f}){cer_msg}",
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
    if scene_cers:
        print(
            f"Overall story ASR quality: mean CER={float(np.mean(scene_cers)):.2f}% | mean WER={float(np.mean(scene_wers)):.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
