#!/usr/bin/env python3
"""End-to-end English -> Kikuyu Shakespeare translation + multi-voice Qwen3-TTS audio renderer.

Stage 1 (--stage translate): runs in .venv with Qwen3-4B LoRA MT (writes translated JSON)
Stage 2 (--stage synthesize): runs in .venv-qwen with Qwen3-TTS-1.7B (renders multi-voice WAVs + full audiobook + dark-mode HTML reader)
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_numbers import normalize_kikuyu_numbers


SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."


def split_for_tts(text: str, max_chars: int = 170) -> list[str]:
    """Split long passages cleanly on sentence boundaries so Qwen3-TTS stays crisp and well within training lengths."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text] if text else []
    sentences = [s.strip() for s in re.split(r"(?<=[.?!;])\s+", text) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sentences:
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip() if cur else s
    if cur:
        chunks.append(cur)
    return chunks or [text]


def run_translate(args: argparse.Namespace) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    items = json.loads(Path(args.input_json).read_text(encoding="utf-8"))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.mt_adapter or args.mt_base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.mt_base_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
    )
    if args.mt_adapter:
        model = PeftModel.from_pretrained(model, args.mt_adapter)
    model.eval()

    with torch.inference_mode():
        for i in range(0, len(items), args.batch_size):
            batch = items[i : i + args.batch_size]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": x["en"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for x in batch
            ]
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=1.08,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
            for item, kik in zip(batch, decoded):
                item["kik"] = kik.strip()
                print(f"[{item['id']:02d}] {item['speaker']:8s}\n  EN : {item['en']}\n  KIK: {item['kik']}\n", flush=True)

    out_path = Path(args.translated_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved translated script -> {out_path}", flush=True)


def run_synthesize(args: argparse.Namespace) -> None:
    from eval_qwen3_checkpoint import strip_isolated_edge_clicks
    from qwen_tts import Qwen3TTSModel

    items = json.loads(Path(args.translated_json).read_text(encoding="utf-8"))
    out_dir = Path(args.output_dir).resolve()
    clips_dir = out_dir / "shakespeare_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tts = Qwen3TTSModel.from_pretrained(
        args.tts_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
    )

    # Voice casting: clean click-free studio Waxal voices
    male_ref = args.male_ref if Path(args.male_ref).is_file() else args.female_ref
    female_ref = args.female_ref
    male_prompt = tts.create_voice_clone_prompt(ref_audio=male_ref, x_vector_only_mode=True)
    female_prompt = tts.create_voice_clone_prompt(ref_audio=female_ref, x_vector_only_mode=True)

    female_speakers = {"OPHELIA", "QUEEN", "NARRATOR"}
    full_parts: list[np.ndarray] = []
    sample_rate = 24000
    prev_speaker = None

    for item in items:
        spk = item["speaker"]
        vprompt = female_prompt if spk in female_speakers else male_prompt
        voice_tag = "waxal_Female_1_clean" if spk in female_speakers else "waxal_Male_1_clean"
        text = normalize_kikuyu_numbers(item["kik"])
        sub_chunks = split_for_tts(text, max_chars=155)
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
                    break
                if best_wav is None or abs(cps_c - 13.5) < abs(best_cps - 13.5):
                    best_wav, best_cps = cand, cps_c
            sub_wav = best_wav if best_wav is not None else np.zeros(0, dtype=np.float32)
            rms = float(np.sqrt(np.mean(sub_wav**2))) if sub_wav.size else 0.0
            if rms > 0.005:
                sub_wav = np.clip(sub_wav * (0.125 / rms), -0.88, 0.88)
            if sub_wavs:
                sub_wavs.append(np.zeros(int(sample_rate * 0.24), dtype=np.float32))
            sub_wavs.append(sub_wav)
        wav = np.concatenate(sub_wavs) if sub_wavs else np.zeros(0, dtype=np.float32)
        # Uniform RMS leveling across all dialogue turns
        rms = float(np.sqrt(np.mean(wav**2))) if wav.size else 0.0
        if rms > 0.005:
            wav = np.clip(wav * (0.125 / rms), -0.88, 0.88)

        clip_name = f"turn_{int(item['id']):02d}_{spk.lower()}.wav"
        clip_path = clips_dir / clip_name
        sf.write(clip_path, wav, sr)
        dur = len(wav) / float(sr)
        item["voice"] = voice_tag
        item["wav_rel"] = f"shakespeare_clips/{clip_name}"
        item["duration_sec"] = round(dur, 2)
        print(f"  [{item['id']:02d}] {spk:8s} ({voice_tag}) -> {dur:.2f}s", flush=True)

        if full_parts:
            gap_sec = 0.65 if spk != prev_speaker else 0.35
            full_parts.append(np.zeros(int(sr * gap_sec), dtype=np.float32))
        full_parts.append(wav)
        prev_speaker = spk

    full_audio = np.concatenate(full_parts) if full_parts else np.zeros(0, dtype=np.float32)
    full_wav_path = out_dir / "hamlet_act3_scene1_kikuyu.wav"
    sf.write(full_wav_path, full_audio, sample_rate)
    total_dur = len(full_audio) / float(sample_rate)
    print(f"Wrote full audiobook WAV: {full_wav_path} ({total_dur/60:.2f} min)", flush=True)

    # Render dark-mode interactive side-by-side reader & audio player
    cards = []
    for item in items:
        badge_color = "#a371f7" if item["speaker"] in female_speakers else "#58a6ff"
        cards.append(
            f"""
        <article class="turn">
          <div class="meta">
            <span class="spk" style="border-color:{badge_color};color:{badge_color}">{html.escape(item['speaker'])}</span>
            <span class="dur">#{item['id']:02d} &middot; {item['duration_sec']:.2f}s &middot; {html.escape(item['voice'])}</span>
          </div>
          <div class="cols">
            <div><h4>English (Shakespeare)</h4><p class="en">{html.escape(item['en'])}</p></div>
            <div><h4>Kikuyu (Qwen3-4B MT)</h4><p class="kik">{html.escape(item['kik'])}</p></div>
          </div>
          <audio controls preload="metadata" src="{html.escape(item['wav_rel'])}"></audio>
        </article>"""
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Shakespeare in Kikuyu — Hamlet Act III, Scene 1</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #e6edf3; background: #0d1117; }}
    main {{ max-width: 1020px; margin: 0 auto; padding: 28px 20px 60px; }}
    h1 {{ margin: 0 0 6px; font-size: 28px; color: #f0f6fc; }}
    .sub {{ color: #8b949e; margin: 0 0 20px; }}
    .hero {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 18px; margin-bottom: 24px; }}
    .hero h2 {{ margin: 0 0 8px; font-size: 16px; color: #f0f6fc; }}
    .turn {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 14px; }}
    .meta {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
    .spk {{ font-size: 12px; font-weight: 700; border: 1px solid; border-radius: 999px; padding: 2px 10px; letter-spacing: 0.04em; }}
    .dur {{ font-size: 12px; color: #8b949e; }}
    .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 12px; }}
    @media (max-width: 720px) {{ .cols {{ grid-template-columns: 1fr; }} }}
    h4 {{ margin: 0 0 5px; font-size: 12px; text-transform: uppercase; color: #8b949e; letter-spacing: 0.04em; }}
    p {{ margin: 0; line-height: 1.55; font-size: 15px; }}
    .en {{ color: #c9d1d9; }}
    .kik {{ color: #f0f6fc; font-weight: 500; }}
    audio {{ width: 100%; height: 36px; color-scheme: dark; }}
  </style>
</head>
<body>
  <main>
    <h1>Hamlet in Kikuyu &mdash; Act III, Scene 1</h1>
    <p class="sub">End-to-end Kikuyu pipeline: <strong>Qwen3-4B Kikuyu LoRA MT</strong> &rarr; <strong>Qwen3-TTS-1.7B Kikuyu (4.92 MOS)</strong> &middot; {len(items)} segments &middot; {total_dur/60:.2f} min total</p>
    <section class="hero">
      <h2>Full Continuous Multi-Voice Audiobook ({total_dur/60:.2f} min)</h2>
      <audio controls preload="metadata" src="hamlet_act3_scene1_kikuyu.wav"></audio>
    </section>
    {"".join(cards)}
  </main>
</body>
</html>
"""
    html_path = out_dir / "shakespeare_kikuyu.html"
    html_path.write_text(page, encoding="utf-8")
    Path(args.translated_json).write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote interactive reader -> {html_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["translate", "synthesize"], required=True)
    parser.add_argument("--input-json", default="data/shakespeare/hamlet_act3_scene1.json")
    parser.add_argument("--translated-json", default="artifacts/tts_eval/local_v2_comparison/hamlet_act3_scene1_translated.json")
    parser.add_argument("--mt-base-model", default="models/Qwen3-4B-HF")
    parser.add_argument("--mt-adapter", default="artifacts/qwen3_4b_en_kik_mt/qwen3_4b_lora_r64_v1/checkpoint-best")
    parser.add_argument("--batch-size", type=int, default=8)
    # Private Pro content checkpoint (CTC-cleaned Pro v4 + v3 soup — not for public HF release)
    parser.add_argument(
        "--tts-checkpoint",
        default="artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_pro_v4_soup_v3_v4",
    )
    parser.add_argument("--female-ref", default="data/qwen3_tts_kikuyu_80h/speaker_refs/waxal_Female_1_clean.wav")
    parser.add_argument("--male-ref", default="data/qwen3_tts_kikuyu_80h/speaker_refs/waxal_Male_1_clean.wav")
    parser.add_argument("--output-dir", default="artifacts/tts_eval/local_v2_comparison")
    args = parser.parse_args()

    if args.stage == "translate":
        run_translate(args)
    else:
        run_synthesize(args)


if __name__ == "__main__":
    main()
