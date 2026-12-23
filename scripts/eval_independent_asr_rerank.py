#!/usr/bin/env python3
"""Independent (non-MMS) Kikuyu ASR verification of the Muruthi na Mbia reranking ablation.

Addresses circularity (Goodhart's Law) when facebook/mms-1b-all is used for
Best-of-4 reranking by evaluating all 4 pipelines (4 x 12 = 48 scene WAVs)
under independent, non-MMS Kikuyu ASR architectures:
  1. badrex/w2v-bert-2.0-kikuyu-asr  (W2V-BERT 2.0 CTC, trained on ANV-KE)
  2. Kiragu/whisper-small-kikuyu-v5  (Whisper Small seq2seq)
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from transformers import AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor

BASE = Path("/home/kihahu/src/kikuyu-tts/artifacts/tts_eval/local_v2_comparison")
OUT_JSON = Path("/home/kihahu/src/kikuyu-tts/results/independent_asr_story_ablation.json")

PIPELINES = [
    ("v1_single", "lion_and_mouse_storybook.json"),
    ("v3_single", "lion_and_mouse_v3_pro_storybook.json"),
    ("v4_s600_bo4", "lion_and_mouse_v4_step600_rerank_storybook.json"),
    ("v4_soup_bo4", "lion_and_mouse_v4_soup_rerank_storybook.json"),
]


def norm_text(s: str, strip_diacritics: bool = False) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    if strip_diacritics:
        s = "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^\w\s']", " ", s, flags=re.UNICODE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def edit_distance(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def wer_cer(ref: str, hyp: str, strip_diacritics: bool = False) -> tuple[float, float]:
    r = norm_text(ref, strip_diacritics)
    h = norm_text(hyp, strip_diacritics)
    rw, hw = r.split(), h.split()
    wer = 100.0 * edit_distance(rw, hw) / max(1, len(rw))
    cer = 100.0 * edit_distance(list(r), list(h)) / max(1, len(r))
    return wer, cer


@torch.no_grad()
def eval_w2v_bert(model_id: str, records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id).to(device).eval()

    out: dict[str, Any] = {}
    for tag, scenes in records.items():
        wers, cers, wers_nd, cers_nd = [], [], [], []
        per_scene = []
        for s in scenes:
            wav, _ = librosa.load(str(BASE / s["wav_rel"]), sr=16000)
            inp = proc(wav, sampling_rate=16000, return_tensors="pt")
            inp = {k: v.to(device) for k, v in inp.items()}
            logits = model(**inp).logits
            pred_ids = torch.argmax(logits, dim=-1)
            hyp = proc.batch_decode(pred_ids)[0].strip()
            ref = s.get("kik") or s.get("text_tts") or s.get("text") or s.get("kikuyu") or ""
            w, c = wer_cer(ref, hyp, False)
            wnd, cnd = wer_cer(ref, hyp, True)
            wers.append(w)
            cers.append(c)
            wers_nd.append(wnd)
            cers_nd.append(cnd)
            per_scene.append({"scene": s.get("scene_id", len(per_scene) + 1), "wer": round(w, 2), "cer": round(c, 2), "hyp": hyp})
        out[tag] = {
            "mean_wer": round(float(np.mean(wers)), 2),
            "mean_cer": round(float(np.mean(cers)), 2),
            "worst_cer": round(float(np.max(cers)), 2),
            "mean_wer_nodiac": round(float(np.mean(wers_nd)), 2),
            "mean_cer_nodiac": round(float(np.mean(cers_nd)), 2),
            "scenes": per_scene,
        }
        print(f"[w2v-bert] {tag:14s} | WER={out[tag]['mean_wer']:5.2f}% | CER={out[tag]['mean_cer']:5.2f}% (worst={out[tag]['worst_cer']:5.2f}%) | no-diac CER={out[tag]['mean_cer_nodiac']:5.2f}%", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


@torch.no_grad()
def eval_whisper(model_id: str, records: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()

    out: dict[str, Any] = {}
    for tag, scenes in records.items():
        wers, cers, wers_nd, cers_nd = [], [], [], []
        per_scene = []
        for s in scenes:
            wav, _ = librosa.load(str(BASE / s["wav_rel"]), sr=16000)
            inp = proc(wav, sampling_rate=16000, return_tensors="pt")
            feats = inp.input_features.to(device=device, dtype=torch.float16)
            gen = model.generate(feats, max_new_tokens=220)
            hyp = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
            ref = s.get("kik") or s.get("text_tts") or s.get("text") or s.get("kikuyu") or ""
            w, c = wer_cer(ref, hyp, False)
            wnd, cnd = wer_cer(ref, hyp, True)
            wers.append(w)
            cers.append(c)
            wers_nd.append(wnd)
            cers_nd.append(cnd)
            per_scene.append({"scene": s.get("scene_id", len(per_scene) + 1), "wer": round(w, 2), "cer": round(c, 2), "hyp": hyp})
        out[tag] = {
            "mean_wer": round(float(np.mean(wers)), 2),
            "mean_cer": round(float(np.mean(cers)), 2),
            "worst_cer": round(float(np.max(cers)), 2),
            "mean_wer_nodiac": round(float(np.mean(wers_nd)), 2),
            "mean_cer_nodiac": round(float(np.mean(cers_nd)), 2),
            "scenes": per_scene,
        }
        print(f"[whisper ] {tag:14s} | WER={out[tag]['mean_wer']:5.2f}% | CER={out[tag]['mean_cer']:5.2f}% (worst={out[tag]['worst_cer']:5.2f}%) | no-diac CER={out[tag]['mean_cer_nodiac']:5.2f}%", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main() -> None:
    records: dict[str, list[dict[str, Any]]] = {}
    for tag, fn in PIPELINES:
        data = json.loads((BASE / fn).read_text(encoding="utf-8"))
        scenes = data if isinstance(data, list) else data.get("scenes", [])
        records[tag] = scenes
        print(f"Loaded {tag}: {len(scenes)} scenes (sample text: {(scenes[0].get('kik') or scenes[0].get('text_tts') or '')[:60]})", flush=True)

    res: dict[str, Any] = {}
    try:
        res["badrex/w2v-bert-2.0-kikuyu-asr"] = eval_w2v_bert("badrex/w2v-bert-2.0-kikuyu-asr", records)
    except Exception as e:
        print("w2v-bert error:", e, flush=True)
        res["badrex/w2v-bert-2.0-kikuyu-asr_error"] = str(e)

    try:
        res["Kiragu/whisper-small-kikuyu-v5"] = eval_whisper("Kiragu/whisper-small-kikuyu-v5", records)
    except Exception as e:
        print("whisper error:", e, flush=True)
        res["Kiragu/whisper-small-kikuyu-v5_error"] = str(e)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
