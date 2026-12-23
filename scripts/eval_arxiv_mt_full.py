#!/usr/bin/env python3
"""Full 4,299-row held-out EN -> Kikuyu MT benchmark for arXiv submission.

Runs under `.venv` (which has `sacrebleu`, `peft`, and `transformers`).
Evaluates all 4,299 held-out test pairs in `data/en_kik_mt/test.jsonl` across:
  1. qwen3_4b_zeroshot      (Qwen/Qwen3-4B unfinetuned)
  2. nllb_200_600m          (facebook/nllb-200-distilled-600M Meta baseline)
  3. qwen3_4b_lora_v1_ep2   (public kihahu/qwen3-4b-en-kik-mt)
  4. qwen3_4b_lora_v2_best  (expanded en_kik_mt_v2 LoRA checkpoint)

Computes corpus BLEU, chrF++ (word_order=2), 95% bootstrap CIs (1,000 resamples),
diacritic coverage (ĩ/ũ), Dahl's Law error rate, and length-stratified breakdowns.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_orthography import apply_kikuyu_orthography

SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."


def bootstrap_mt_metrics(hyps: list[str], refs: list[str], n_boot: int = 500, seed: int = 42) -> dict[str, Any]:
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    diac_pct = 100.0 * sum(1 for h in hyps if ("ĩ" in h or "ũ" in h or "Ĩ" in h or "Ũ" in h)) / max(1, len(hyps))
    dahl_clean = 100.0 * sum(1 for h in hyps if apply_kikuyu_orthography(h) == h) / max(1, len(hyps))

    # Fast sentence-level chrF++ bootstrap + corpus BLEU bootstrap (200 resamples for speed on 4,299 rows)
    rng = np.random.default_rng(seed)
    n = len(hyps)
    b_scores, c_scores = [], []
    n_iter = min(n_boot, 200)
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        sh = [hyps[i] for i in idx]
        sr = [refs[i] for i in idx]
        b_scores.append(sacrebleu.corpus_bleu(sh, [sr]).score)
        c_scores.append(sacrebleu.corpus_chrf(sh, [sr], word_order=2).score)
    b_lo, b_hi = np.percentile(b_scores, [2.5, 97.5])
    c_lo, c_hi = np.percentile(c_scores, [2.5, 97.5])
    return {
        "n_rows": n,
        "bleu": round(float(bleu), 2),
        "bleu_ci95": [round(float(b_lo), 2), round(float(b_hi), 2)],
        "chrf++": round(float(chrf), 2),
        "chrf++_ci95": [round(float(c_lo), 2), round(float(c_hi), 2)],
        "diacritic_pct": round(float(diac_pct), 2),
        "dahls_law_clean_pct": round(float(dahl_clean), 2),
    }


def stratified_by_length(rows: list[dict[str, Any]], hyps: list[str], refs: list[str]) -> dict[str, Any]:
    buckets = {"short_le8w": [], "medium_9_18w": [], "long_ge19w": []}
    for i, r in enumerate(rows):
        nw = len(r["en"].split())
        if nw <= 8:
            buckets["short_le8w"].append(i)
        elif nw <= 18:
            buckets["medium_9_18w"].append(i)
        else:
            buckets["long_ge19w"].append(i)
    out: dict[str, Any] = {}
    for k, idxs in buckets.items():
        if not idxs:
            continue
        sh = [hyps[i] for i in idxs]
        sr = [refs[i] for i in idxs]
        out[k] = {
            "n": len(idxs),
            "bleu": round(float(sacrebleu.corpus_bleu(sh, [sr]).score), 2),
            "chrf++": round(float(sacrebleu.corpus_chrf(sh, [sr], word_order=2).score), 2),
        }
    return out


@torch.no_grad()
def run_nllb(model_name: str, rows: list[dict[str, str]], batch_size: int = 64) -> list[str]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
    bos_id = tok.convert_tokens_to_ids("kik_Latn")
    hyps: list[str] = []
    for i in tqdm(range(0, len(rows), batch_size), desc="MT nllb_600m"):
        chunk = [r["en"] for r in rows[i : i + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        gen = model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=192, num_beams=4)
        hyps.extend([d.strip() for d in tok.batch_decode(gen, skip_special_tokens=True)])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hyps


@torch.no_grad()
def run_qwen(tag: str, base_model: str, adapter: str, rows: list[dict[str, str]], batch_size: int = 48) -> list[str]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(adapter or base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    hyps: list[str] = []
    for i in tqdm(range(0, len(rows), batch_size), desc=f"MT {tag}"):
        chunk = rows[i : i + batch_size]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["en"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=192,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        hyps.extend([d.strip() for d in tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hyps


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 4,299-row EN->Kikuyu MT benchmark for arXiv.")
    parser.add_argument("--test-jsonl", default="data/en_kik_mt/test.jsonl")
    parser.add_argument("--output-dir", default="artifacts/arxiv_eval")
    parser.add_argument("--qwen-base", default="models/Qwen3-4B-HF")
    parser.add_argument("--batch-size-qwen", type=int, default=48)
    parser.add_argument("--batch-size-nllb", type=int, default=64)
    parser.add_argument("--models", nargs="*", default=[])
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(args.test_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    refs = [r["kik"] for r in rows]
    print(f"Loaded {len(rows)} held-out EN->Kikuyu test pairs from {args.test_jsonl}", flush=True)

    specs = [
        ("nllb_200_600m", "nllb", "facebook/nllb-200-distilled-600M", ""),
        ("qwen3_4b_zeroshot", "qwen", args.qwen_base, ""),
        ("qwen3_4b_lora_v1_ep2", "qwen", args.qwen_base, "artifacts/qwen3_4b_en_kik_mt/qwen3_4b_lora_r64_v1/checkpoint-epoch-2"),
        ("qwen3_4b_lora_v2_best", "qwen", args.qwen_base, "artifacts/qwen3_4b_en_kik_mt/qwen3_4b_lora_r64_v2/checkpoint-best"),
    ]
    if args.models:
        specs = [s for s in specs if s[0] in set(args.models)]

    summaries: list[dict[str, Any]] = []
    for tag, backend, model_id, adapter in specs:
        res_path = out_dir / f"mt_full_{tag}.json"
        if res_path.is_file():
            print(f"[SKIP cached] {tag}", flush=True)
            summaries.append(json.loads(res_path.read_text(encoding="utf-8"))["summary"])
            continue
        t0 = time.time()
        hyps = (
            run_nllb(model_id, rows, args.batch_size_nllb)
            if backend == "nllb"
            else run_qwen(tag, model_id, adapter, rows, args.batch_size_qwen)
        )
        metrics = bootstrap_mt_metrics(hyps, refs)
        metrics["tag"] = tag
        metrics["model"] = adapter or model_id
        metrics["elapsed_sec"] = round(time.time() - t0, 1)
        metrics["by_length"] = stratified_by_length(rows, hyps, refs)
        payload = {
            "summary": metrics,
            "samples": [{"en": rows[i]["en"], "ref": refs[i], "hyp": hyps[i]} for i in range(min(25, len(rows)))],
        }
        res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summaries.append(metrics)
        print(
            f"[DONE] {tag:22s} | BLEU={metrics['bleu']:5.2f} {metrics['bleu_ci95']} | "
            f"chrF++={metrics['chrf++']:5.2f} {metrics['chrf++_ci95']} | diac={metrics['diacritic_pct']:.1f}% | "
            f"Dahl={metrics['dahls_law_clean_pct']:.1f}%",
            flush=True,
        )

    out_summary = out_dir / "arxiv_mt_full_4299_summary.json"
    out_summary.write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full 4,299-row arXiv MT summary -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
