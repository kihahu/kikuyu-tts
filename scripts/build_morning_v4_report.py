#!/usr/bin/env python3
"""Score official 12-prompt + Mũrũthi na Mbĩa A/B/C/D and build morning_v4_report.html."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC


def norm_kik(s: str) -> str:
    s = re.sub(r"[^a-zĩũ' -]+", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def edit_dist(a, b) -> int:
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


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all")
    proc.tokenizer.set_target_lang("kik")
    model.load_adapter("kik")
    model.eval().to(device)

    @torch.inference_mode()
    def transcribe(wav_path: Path) -> str:
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != 16000:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        inp = proc(wav, sampling_rate=16000, return_tensors="pt", padding=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
            logits = model(inp.input_values.to(device)).logits
        return proc.batch_decode(torch.argmax(logits, dim=-1))[0].strip()

    # 1. Score official 12-prompt manifests (ex-p10 and all)
    official_scores = {}
    for tag, mpath in [
        ("v1_step1000_official", Path("artifacts/tts_eval/local_v2_comparison/16_waxal_clean_manifest.csv")),
        ("v4_step600_official", Path("artifacts/tts_eval/prosody_v2/official_12p/v4_step600_manifest.csv")),
        ("v4_soup_v3_v4_official", Path("artifacts/tts_eval/prosody_v2/official_12p/v4_soup_v3_v4_manifest.csv")),
    ]:
        if not mpath.is_file():
            continue
        rows = list(csv.DictReader(open(mpath)))
        w_all, c_all, w_ex, c_ex, durs = [], [], [], [], []
        for r in rows:
            hyp = transcribe(Path(r["wav"]))
            w, c = wer_cer(r["text"], hyp)
            w_all.append(w)
            c_all.append(c)
            durs.append(float(r["duration_sec"]))
            if r["prompt_id"] != "p10":
                w_ex.append(w)
                c_ex.append(c)
        official_scores[tag] = {
            "ex_p10_wer": round(float(np.mean(w_ex)), 2),
            "ex_p10_cer": round(float(np.mean(c_ex)), 2),
            "all_wer": round(float(np.mean(w_all)), 2),
            "all_cer": round(float(np.mean(c_all)), 2),
            "mean_dur_s": round(float(np.mean(durs)), 2),
        }
    print("=== OFFICIAL 12-PROMPT SCORES (ex-p10) ===", json.dumps(official_scores, indent=2))

    # 2. Score Mũrũthi na Mbĩa across v1, v3, v4_soup+Bo4, v4_step600+Bo4
    web_root = Path("artifacts/tts_eval/local_v2_comparison")
    story_versions = [
        ("v1", "lion_and_mouse_storybook.json", "lion_and_mouse_kikuyu.wav"),
        ("v3_pro", "lion_and_mouse_v3_pro_storybook.json", "lion_and_mouse_kikuyu_v3_pro.wav"),
        ("v4_soup_bo4", "lion_and_mouse_v4_soup_rerank_storybook.json", "lion_and_mouse_kikuyu_v4_soup_rerank.wav"),
        ("v4_step600_bo4", "lion_and_mouse_v4_step600_rerank_storybook.json", "lion_and_mouse_kikuyu_v4_step600_rerank.wav"),
    ]
    story_data = {}
    story_summary = {}
    for stag, jname, full_wav in story_versions:
        jp = web_root / jname
        if not jp.is_file():
            continue
        items = json.loads(jp.read_text(encoding="utf-8"))
        wers, cers = [], []
        for it in items:
            hyp = transcribe(web_root / it["wav_rel"])
            w, c = wer_cer(it["kik"], hyp)
            it["eval_wer"] = round(w, 1)
            it["eval_cer"] = round(c, 1)
            it["eval_hyp"] = hyp
            wers.append(w)
            cers.append(c)
        story_data[stag] = {"items": items, "full_wav": full_wav}
        story_summary[stag] = {
            "mean_wer": round(float(np.mean(wers)), 2),
            "mean_cer": round(float(np.mean(cers)), 2),
            "max_scene_cer": round(float(np.max(cers)), 2),
            "total_dur_s": round(sum(float(x.get("duration_sec") or 0) for x in items), 1),
        }
    print("=== MŨRŨTHI NA MBĨA FULL STORY ASR ===", json.dumps(story_summary, indent=2))

    conv_sb = json.loads(Path("artifacts/tts_eval/prosody_v2/v4_full_scoreboard.json").read_text())
    report_json = {
        "official_12p": official_scores,
        "story_muruthi_na_mbia": story_summary,
        "conversational_12p": conv_sb,
    }
    Path("artifacts/tts_eval/prosody_v2/morning_v4_summary.json").write_text(
        json.dumps(report_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. Build interactive morning_v4_report.html
    html = ["""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Morning Pro v4 Report — Kikuyu TTS</title>
<style>
body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; max-width: 1180px; }
h1, h2 { color: #f8fafc; } .sub { color: #94a3b8; margin-bottom: 18px; }
table { border-collapse: collapse; width: 100%; margin-bottom: 24px; }
th, td { border: 1px solid #334155; padding: 8px 10px; text-align: right; font-size: 0.9rem; }
th:first-child, td:first-child { text-align: left; }
th { background: #1e293b; } tr.hl { background: #132a1c; font-weight: 600; }
.card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; }
.cell { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }
.cell.pro { border-color: #22c55e; }
.tag { font-weight: 700; font-size: 0.85rem; margin-bottom: 6px; }
.meta { font-size: 0.76rem; color: #94a3b8; margin-top: 5px; line-height: 1.38; }
.kik { font-weight: 600; margin-bottom: 8px; }
audio { width: 100%; height: 34px; }
</style></head><body>
<h1>Good Morning — Kikuyu TTS Pro v4 Overnight Report</h1>
<p class="sub">CTC forced-aligned 70.2h spontaneous Kikuyu (8.0% mean CTC CER) + 15.9% dirty scripted rows scrubbed + Model Souping + MMS-1B Best-of-4 ASR Reranking.</p>
"""]

    html.append("<h2>1. Full Story Pronunciation Audit — <em>Mũrũthi na Mbĩa</em> (12 Scenes)</h2>")
    html.append("<table><tr><th>Version</th><th>Mean WER ↓</th><th>Mean CER ↓</th><th>Worst Scene CER ↓</th><th>Audio</th></tr>")
    for stag, label in [
        ("v1", "v1 (published step-1000)"),
        ("v3_pro", "Pro v3 (unscripted step-400, 1-pass)"),
        ("v4_soup_bo4", "Pro v4_soup_v3_v4 + Best-of-4 ASR Rerank"),
        ("v4_step600_bo4", "Pro v4_step600 + Best-of-4 ASR Rerank"),
    ]:
        if stag not in story_summary:
            continue
        s = story_summary[stag]
        cls = " class='hl'" if stag.startswith("v4") else ""
        html.append(
            f"<tr{cls}><td>{label}</td><td>{s['mean_wer']}%</td><td>{s['mean_cer']}%</td><td>{s['max_scene_cer']}%</td>"
            f"<td><audio controls preload='none' src='{story_data[stag]['full_wav']}'></audio></td></tr>"
        )
    html.append("</table>")

    html.append("<h2>2. Official 12-Prompt Suite (<code>kikuyu_prompts.txt</code>, ex-p10)</h2>")
    html.append("<table><tr><th>Model</th><th>ex-p10 WER ↓</th><th>ex-p10 CER ↓</th><th>Mean Dur</th></tr>")
    for tag, m in official_scores.items():
        cls = " class='hl'" if "v4" in tag else ""
        html.append(f"<tr{cls}><td>{tag}</td><td>{m['ex_p10_wer']}%</td><td>{m['ex_p10_cer']}%</td><td>{m['mean_dur_s']}s</td></tr>")
    html.append("</table>")

    html.append("<h2>3. Conversational 12-Prompt Suite (v1 → v4 &amp; Model Soups)</h2>")
    html.append("<table><tr><th>Condition</th><th>WER ↓</th><th>CER ↓</th><th>F0 Span (st)</th><th>Q-vs-S Contrast</th><th>Pause %</th><th>Pace (ch/s)</th></tr>")
    keys = [
        "v1_xvec", "v2_step400_xvec", "v2_step400_icl", "v3_step400_xvec", "v3_step400_icl",
        "soup_v2_v3_xvec", "v4_step400_xvec", "v4_step600_xvec", "v4_step600_icl",
        "v4_step800_xvec", "v4_soup_400_600_xvec", "v4_soup_v3_v4_xvec", "v4_soup_v3_v4_icl",
    ]
    for k in keys:
        if k not in conv_sb:
            continue
        m = conv_sb[k]
        cls = " class='hl'" if k in ("v4_soup_v3_v4_xvec", "v4_step600_xvec", "v4_step600_icl") else ""
        qvs = f"{m.get('q_vs_s_contrast_st', 0):+.2f} st" if "q_vs_s_contrast_st" in m else "—"
        html.append(
            f"<tr{cls}><td>{k}</td><td>{m['wer']}%</td><td>{m['cer']}%</td><td>{m['mean_span_st']}</td>"
            f"<td>{qvs}</td><td>{m['mean_pause_pct']}%</td><td>{m['mean_cps']}</td></tr>"
        )
    html.append("</table>")

    html.append("<h2>4. Scene-by-Scene Story Listening — <em>Mũrũthi na Mbĩa</em></h2>")
    active_tags = [t for t in ("v1", "v3_pro", "v4_soup_bo4", "v4_step600_bo4") if t in story_data]
    n_scenes = len(story_data[active_tags[0]]["items"])
    for idx in range(n_scenes):
        base_item = story_data[active_tags[0]]["items"][idx]
        html.append(f"<div class='card'><div class='kik'>Scene {base_item['id']:02d} ({base_item.get('speaker','')}) — {base_item['kik']}</div><div class='grid'>")
        for stag in active_tags:
            it = story_data[stag]["items"][idx]
            cls = "cell pro" if stag.startswith("v4") else "cell"
            html.append(
                f"<div class='{cls}'><div class='tag'>{stag}</div>"
                f"<audio controls preload='none' src='{it['wav_rel']}'></audio>"
                f"<div class='meta'>Dur: {it.get('duration_sec','?')}s · CER: {it['eval_cer']}% · WER: {it['eval_wer']}%</div></div>"
            )
        html.append("</div></div>")

    html.append("</body></html>")
    out_html = web_root / "morning_v4_report.html"
    out_html.write_text("\n".join(html), encoding="utf-8")
    print(f"Wrote morning dashboard -> {out_html}")


if __name__ == "__main__":
    main()
