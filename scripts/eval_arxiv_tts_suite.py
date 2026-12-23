#!/usr/bin/env python3
"""Paper-grade 200-utterance held-out Kikuyu TTS benchmark for arXiv submission.

Evaluates baselines & ablations on a deterministic, strictly held-out 200-utterance set:
  - 100 scripted utterances from `data/qwen3_tts_kikuyu_80h/val_with_codes.jsonl` (Waxal + ANV val)
  - 100 spontaneous unscripted utterances from `data/qwen3_tts_kikuyu_v4_ctc/unscripted_val_with_codes.jsonl`

Models evaluated:
  1. qwen3_base_zeroshot    (Qwen/Qwen3-TTS-12Hz-1.7B-Base unfinetuned)
  2. meta_mms_tts_kik       (facebook/mms-tts-kik VITS 36M baseline)
  3. v1_step1000_xvec       (public kihahu/qwen3-tts-1.7b-kikuyu, x_vector_only)
  4. v1_step1000_icl        (public v1, ICL mode -> quantifies ICL drift)
  5. v2_step400_xvec        (Mixed ICL+xvec SFT, xvec)
  6. v2_step400_icl         (Mixed ICL+xvec SFT, ICL -> quantifies ICL recovery)
  7. v3_step400_xvec        (Unscripted spontaneous refinement)
  8. v4_step600_xvec        (CTC forced-aligned clean 70h spontaneous + anchors)
  9. v4_step600_icl         (CTC forced-aligned clean v4, ICL mode)
 10. v4_soup_v3_v4_xvec     (Within-basin Model Soup: 0.35 v3_step400 + 0.65 v4_step600)

Metrics (all with 95% bootstrap CIs):
  - Round-trip `facebook/mms-1b-all` (`kik`) WER & CER (overall, scripted, spontaneous)
  - EOS termination rate (% clips < max_dur_cap without hitting max_new_tokens)
  - Mean duration & speaking pace (chars/sec)
  - Zero-shot Speaker Similarity (ECAPA-TDNN cosine similarity vs. unseen speaker's held-out ref)
  - Prosody: F0 pitch span (P10-P90 semitones), F0 std (st), pause ratio (%)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, VitsModel, Wav2Vec2ForCTC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_qwen3_checkpoint import strip_isolated_edge_clicks
from kikuyu_numbers import normalize_kikuyu_numbers
from kikuyu_orthography import apply_kikuyu_orthography
from prepare_conversational_kikuyu import measure_turn_prosody

ASR_SR = 16000
TTS_SR = 24000


def norm_kik(s: str) -> str:
    s = re.sub(r"[^a-zĩũ' -]+", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def edit_dist(a: list[Any] | str, b: list[Any] | str) -> int:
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


def wer_cer(ref: str, hyp: str) -> tuple[float, float]:
    r, h = norm_kik(ref), norm_kik(hyp)
    rw, hw = r.split(), h.split()
    return 100.0 * edit_dist(rw, hw) / max(1, len(rw)), 100.0 * edit_dist(r, h) / max(1, len(r))


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return round(mean, 2), round(mean, 2), round(mean, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(mean, 2), round(float(lo), 2), round(float(hi), 2)


def build_heldout_manifest(out_path: Path, n_scripted: int = 100, n_unscripted: int = 100, seed: int = 42) -> list[dict[str, Any]]:
    """Build deterministic stratified 200-utterance held-out benchmark with speaker references."""
    if out_path.is_file():
        return [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    rng = random.Random(seed)
    manifest: list[dict[str, Any]] = []

    # 1. Scripted held-out val (from 80h val_with_codes.jsonl — Waxal + ANV val)
    scr_rows = [json.loads(l) for l in Path("data/qwen3_tts_kikuyu_80h/val_with_codes.jsonl").read_text().splitlines() if l.strip()]
    # Pair each scripted utterance with a clean reference text from the same speaker (for ICL)
    scr_by_spk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in scr_rows:
        txt = (r.get("text") or "").strip()
        if 25 <= len(txt) <= 185 and Path(r["ref_audio"]).is_file():
            scr_by_spk[r["speaker_id"]].append(r)

    scr_pool: list[dict[str, Any]] = []
    for spk, items in sorted(scr_by_spk.items()):
        rng.shuffle(items)
        # Pick 1 concise reference text for this speaker for ICL mode
        ref_txt_item = next((x for x in items if 30 <= len(x["text"]) <= 120), items[0])
        ref_audio = ref_txt_item["ref_audio"]
        ref_text = ref_txt_item["text"]
        for it in items:
            if it["text"] == ref_text and len(items) > 1:
                continue
            scr_pool.append(
                {
                    "domain_split": "scripted",
                    "source": it.get("source", "anv_val"),
                    "speaker_id": spk,
                    "text": it["text"],
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                    "gt_dur_sec": float(it.get("duration_sec") or 0.0),
                }
            )
    rng.shuffle(scr_pool)
    # Stratified mix: ~30 Waxal + ~70 ANV val
    waxal_sel = [x for x in scr_pool if x["source"] == "waxal"][:30]
    anv_sel = [x for x in scr_pool if x["source"] != "waxal"][: n_scripted - len(waxal_sel)]
    manifest.extend(waxal_sel + anv_sel)

    # 2. Spontaneous unscripted held-out val (from v4 CTC unscripted val across unseen speakers)
    unscr_rows = [json.loads(l) for l in Path("data/qwen3_tts_kikuyu_v4_ctc/unscripted_val_with_codes.jsonl").read_text().splitlines() if l.strip()]
    unscr_by_spk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in unscr_rows:
        txt = (r.get("text") or "").strip()
        ref_p = Path(r["ref_audio"])
        if 30 <= len(txt) <= 185 and ref_p.is_file() and ref_p.with_suffix(".txt").is_file():
            unscr_by_spk[r["speaker_id"]].append(r)

    # Round-robin across ALL unseen unscripted speakers so speaker diversity is maximized
    spks = sorted(unscr_by_spk.keys())
    rng.shuffle(spks)
    for spk in spks:
        rng.shuffle(unscr_by_spk[spk])

    unscr_sel: list[dict[str, Any]] = []
    idx = 0
    while len(unscr_sel) < n_unscripted:
        added_any = False
        for spk in spks:
            if len(unscr_sel) >= n_unscripted:
                break
            items = unscr_by_spk[spk]
            if idx < len(items):
                it = items[idx]
                ref_p = Path(it["ref_audio"])
                ref_text = ref_p.with_suffix(".txt").read_text(encoding="utf-8").strip()
                if it["text"] != ref_text:
                    unscr_sel.append(
                        {
                            "domain_split": "spontaneous",
                            "source": "anv_unscripted_val",
                            "speaker_id": spk,
                            "text": it["text"],
                            "ref_audio": str(ref_p),
                            "ref_text": ref_text,
                            "gt_dur_sec": float(it.get("duration_sec") or 0.0),
                        }
                    )
                    added_any = True
        idx += 1
        if not added_any:
            break

    manifest.extend(unscr_sel)
    for i, m in enumerate(manifest, 1):
        m["utt_id"] = f"u{i:03d}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for m in manifest:
            fh.write(json.dumps(m, ensure_ascii=False) + "\n")
    return manifest


class SharedScorers:
    """Shared MMS-1B (`kik`) ASR + Qwen3 ECAPA speaker encoder for uniform evaluation across all models."""

    def __init__(self, ecapa_model_path: str, device: str = "cuda:0") -> None:
        from qwen_tts import Qwen3TTSModel
        from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.mel_fn = mel_spectrogram

        print("Loading shared MMS-1B (kik) ASR scorer...", flush=True)
        self.asr_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
        self.asr_model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all")
        self.asr_proc.tokenizer.set_target_lang("kik")
        self.asr_model.load_adapter("kik")
        self.asr_model.eval().to(self.device)

        print("Loading frozen ECAPA speaker encoder for speaker-similarity scoring...", flush=True)
        tmp_qwen = Qwen3TTSModel.from_pretrained(
            ecapa_model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(self.device)
        )
        self.spk_encoder = tmp_qwen.model.speaker_encoder.eval().to(self.device)
        # Drop talker/tokenizer to keep VRAM minimal
        del tmp_qwen.model.talker
        if hasattr(tmp_qwen.model, "speech_tokenizer"):
            del tmp_qwen.model.speech_tokenizer
        del tmp_qwen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._ref_emb_cache: dict[str, np.ndarray] = {}

    @torch.inference_mode()
    def extract_ecapa(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if wav.size == 0:
            return np.zeros(1, dtype=np.float32)
        w24 = librosa.resample(wav, orig_sr=sr, target_sr=TTS_SR) if sr != TTS_SR else wav
        if len(w24) < 1200:
            w24 = np.pad(w24, (0, 1200 - len(w24)))
        mel = self.mel_fn(
            torch.from_numpy(w24.astype(np.float32)).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)
        emb = self.spk_encoder(mel.to(device=self.device, dtype=torch.bfloat16))[0].float().cpu().numpy()
        return emb / (float(np.linalg.norm(emb)) + 1e-8)

    def ref_ecapa(self, ref_audio_path: str) -> np.ndarray:
        if ref_audio_path not in self._ref_emb_cache:
            wav, sr = sf.read(ref_audio_path, dtype="float32")
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            self._ref_emb_cache[ref_audio_path] = self.extract_ecapa(wav, sr)
        return self._ref_emb_cache[ref_audio_path]

    @torch.inference_mode()
    def transcribe(self, wav: np.ndarray, sr: int) -> str:
        if wav.size == 0:
            return ""
        w16 = librosa.resample(wav, orig_sr=sr, target_sr=ASR_SR) if sr != ASR_SR else wav
        inp = self.asr_proc(w16, sampling_rate=ASR_SR, return_tensors="pt", padding=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            logits = self.asr_model(inp.input_values.to(self.device)).logits
        return self.asr_proc.batch_decode(torch.argmax(logits, dim=-1))[0].strip()


def summarize_rows(tag: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    def agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        wer_m, wer_lo, wer_hi = bootstrap_ci([r["wer"] for r in sub])
        cer_m, cer_lo, cer_hi = bootstrap_ci([r["cer"] for r in sub])
        sim_m, sim_lo, sim_hi = bootstrap_ci([r["spk_cos"] for r in sub])
        span_m, _, _ = bootstrap_ci([r["f0_span_st"] for r in sub if r["f0_span_st"] > 0])
        return {
            "n": len(sub),
            "wer": wer_m,
            "wer_ci95": [wer_lo, wer_hi],
            "cer": cer_m,
            "cer_ci95": [cer_lo, cer_hi],
            "eos_pct": round(100.0 * float(np.mean([1.0 if r["eos_ok"] else 0.0 for r in sub])), 1),
            "spk_cos": sim_m,
            "spk_cos_ci95": [sim_lo, sim_hi],
            "mean_dur_s": round(float(np.mean([r["dur_s"] for r in sub])), 2),
            "mean_cps": round(float(np.mean([r["cps"] for r in sub])), 2),
            "mean_f0_span_st": span_m,
            "mean_pause_pct": round(float(np.mean([r["pause_pct"] for r in sub])), 1),
        }

    return {
        "tag": tag,
        "overall": agg(rows),
        "scripted": agg([r for r in rows if r["domain_split"] == "scripted"]),
        "spontaneous": agg([r for r in rows if r["domain_split"] == "spontaneous"]),
    }


def eval_meta_mms(manifest: list[dict[str, Any]], scorers: SharedScorers, device: str) -> list[dict[str, Any]]:
    tok = AutoTokenizer.from_pretrained("facebook/mms-tts-kik")
    vits = VitsModel.from_pretrained("facebook/mms-tts-kik").to(device).eval()
    sr = int(vits.config.sampling_rate)
    rows: list[dict[str, Any]] = []
    for item in tqdm(manifest, desc="eval meta_mms_tts_kik"):
        txt = normalize_kikuyu_numbers(apply_kikuyu_orthography(item["text"]))
        # MMS VITS expects lowercased vocab chars
        vits_txt = re.sub(r"[^a-zĩũ' -]+", " ", txt.lower())
        vits_txt = re.sub(r"\s+", " ", vits_txt).strip()
        inp = tok(vits_txt, return_tensors="pt").to(device)
        with torch.inference_mode():
            wav = vits(**inp).waveform[0].float().cpu().numpy()
        dur = len(wav) / float(sr)
        hyp = scorers.transcribe(wav, sr)
        w, c = wer_cer(txt, hyp)
        sim = float(np.dot(scorers.extract_ecapa(wav, sr), scorers.ref_ecapa(item["ref_audio"])))
        pros = measure_turn_prosody(librosa.resample(wav, orig_sr=sr, target_sr=TTS_SR), TTS_SR)
        rows.append(
            {
                "utt_id": item["utt_id"],
                "domain_split": item["domain_split"],
                "speaker_id": item["speaker_id"],
                "text": txt,
                "asr_hyp": hyp,
                "wer": round(w, 2),
                "cer": round(c, 2),
                "eos_ok": dur < 22.0,
                "dur_s": round(dur, 2),
                "cps": round(len(txt) / max(dur, 0.1), 2),
                "spk_cos": round(sim, 4),
                "f0_span_st": pros.f0_p10_p90_st,
                "pause_pct": round(pros.pause_ratio * 100.0, 1),
            }
        )
    del vits
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def eval_qwen_model(
    tag: str,
    checkpoint: str,
    mode: str,
    manifest: list[dict[str, Any]],
    scorers: SharedScorers,
    device: str,
    *,
    temperature: float = 0.72,
    top_p: float = 0.88,
    repetition_penalty: float = 1.06,
    max_new_tokens: int = 300,
) -> list[dict[str, Any]]:
    from qwen_tts import Qwen3TTSModel

    tts = Qwen3TTSModel.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
    )
    is_xvec = mode == "xvec"
    prompt_cache: dict[tuple[str, str], Any] = {}
    rows: list[dict[str, Any]] = []

    for idx, item in enumerate(tqdm(manifest, desc=f"eval {tag}")):
        txt = normalize_kikuyu_numbers(apply_kikuyu_orthography(item["text"]))
        key = (item["ref_audio"], "" if is_xvec else item["ref_text"])
        if key not in prompt_cache:
            prompt_cache[key] = tts.create_voice_clone_prompt(
                ref_audio=item["ref_audio"],
                ref_text=None if is_xvec else item["ref_text"],
                x_vector_only_mode=is_xvec,
            )
        torch.manual_seed(42 + idx)
        wavs, sr = tts.generate_voice_clone(
            text=txt,
            language="Auto",
            voice_clone_prompt=prompt_cache[key],
            non_streaming_mode=True,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        wav = strip_isolated_edge_clicks(np.asarray(wavs[0], dtype=np.float32), sr)
        dur = len(wav) / float(sr)
        # max_new_tokens=300 at 12.5 Hz = 24.0s; < 22.8s indicates clean EOS termination
        eos_ok = dur < ((max_new_tokens / 12.5) - 1.2)
        hyp = scorers.transcribe(wav, sr)
        w, c = wer_cer(txt, hyp)
        sim = float(np.dot(scorers.extract_ecapa(wav, sr), scorers.ref_ecapa(item["ref_audio"])))
        pros = measure_turn_prosody(wav, sr)
        rows.append(
            {
                "utt_id": item["utt_id"],
                "domain_split": item["domain_split"],
                "speaker_id": item["speaker_id"],
                "text": txt,
                "asr_hyp": hyp,
                "wer": round(w, 2),
                "cer": round(c, 2),
                "eos_ok": eos_ok,
                "dur_s": round(dur, 2),
                "cps": round(len(txt) / max(dur, 0.1), 2),
                "spk_cos": round(sim, 4),
                "f0_span_st": pros.f0_p10_p90_st,
                "pause_pct": round(pros.pause_ratio * 100.0, 1),
            }
        )

    del tts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 200-utterance arXiv Kikuyu TTS benchmark.")
    parser.add_argument("--output-dir", default="artifacts/arxiv_eval")
    parser.add_argument("--n-scripted", type=int, default=100)
    parser.add_argument("--n-unscripted", type=int, default=100)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--models", nargs="*", default=[], help="Optional subset of model tags to run")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = build_heldout_manifest(out_dir / "heldout_200_manifest.jsonl", args.n_scripted, args.n_unscripted)
    print(f"Loaded held-out manifest: {len(manifest)} utterances ({len({m['speaker_id'] for m in manifest})} unique speakers)", flush=True)

    scorers = SharedScorers("models/Qwen3-TTS-12Hz-1.7B-Base-HF", device=args.device)

    specs = [
        ("qwen3_base_zeroshot", "qwen", "models/Qwen3-TTS-12Hz-1.7B-Base-HF", "xvec"),
        ("meta_mms_tts_kik", "mms", "facebook/mms-tts-kik", "vits"),
        ("v1_step1000_xvec", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_80h_v1/checkpoint-step-1000", "xvec"),
        ("v1_step1000_icl", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_80h_v1/checkpoint-step-1000", "icl"),
        ("v2_step400_xvec", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_expr_icl_v2/checkpoint-step-400", "xvec"),
        ("v2_step400_icl", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_expr_icl_v2/checkpoint-step-400", "icl"),
        ("v3_step400_xvec", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_unscripted_v3/checkpoint-step-400", "xvec"),
        ("v4_step600_xvec", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_pro_v4/checkpoint-step-600", "xvec"),
        ("v4_step600_icl", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_pro_v4/checkpoint-step-600", "icl"),
        ("v4_soup_v3_v4_xvec", "qwen", "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_pro_v4_soup_v3_v4", "xvec"),
    ]
    if args.models:
        specs = [s for s in specs if s[0] in set(args.models)]

    all_summaries: list[dict[str, Any]] = []
    for tag, kind, ckpt, mode in specs:
        res_path = out_dir / f"tts_200_{tag}.json"
        if res_path.is_file():
            print(f"[SKIP cached] {tag} -> {res_path.name}", flush=True)
            cached = json.loads(res_path.read_text(encoding="utf-8"))
            all_summaries.append(cached["summary"])
            continue
        t0 = time.time()
        rows = eval_meta_mms(manifest, scorers, args.device) if kind == "mms" else eval_qwen_model(tag, ckpt, mode, manifest, scorers, args.device)
        summary = summarize_rows(tag, rows)
        summary["elapsed_sec"] = round(time.time() - t0, 1)
        res_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
        all_summaries.append(summary)
        ov = summary["overall"]
        print(
            f"[DONE] {tag:20s} | WER={ov['wer']:5.2f}% {ov['wer_ci95']} | CER={ov['cer']:5.2f}% {ov['cer_ci95']} | "
            f"EOS={ov['eos_pct']:5.1f}% | SpkCos={ov['spk_cos']:.3f} | Span={ov['mean_f0_span_st']:.2f}st",
            flush=True,
        )

    summary_path = out_dir / "arxiv_tts_200_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved unified 200-utterance arXiv TTS summary -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
