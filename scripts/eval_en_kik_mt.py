#!/usr/bin/env python3
"""Evaluate English -> Kikuyu translation models (NLLB or Qwen3 LoRA/base) on held-out test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sacrebleu
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."


@torch.no_grad()
def eval_nllb(model_name: str, rows: list[dict[str, str]], batch_size: int = 32) -> list[str]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.bfloat16, use_safetensors=False).to(device).eval()
    bos_id = tok.convert_tokens_to_ids("kik_Latn")
    hyps: list[str] = []
    for i in range(0, len(rows), batch_size):
        chunk = [r["en"] for r in rows[i : i + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        gen = model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=192, num_beams=4)
        hyps.extend([d.strip() for d in tok.batch_decode(gen, skip_special_tokens=True)])
    return hyps


@torch.no_grad()
def eval_qwen(base_model: str, adapter: str, rows: list[dict[str, str]], batch_size: int = 16) -> list[str]:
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
    for i in range(0, len(rows), batch_size):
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
    return hyps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["nllb", "qwen"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default="")
    parser.add_argument("--test-jsonl", default="data/en_kik_mt/test.jsonl")
    parser.add_argument("--max-rows", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output-json", default="")
    args = parser.parse_args()

    rows = [json.loads(l) for l in Path(args.test_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_rows > 0:
        rows = rows[: args.max_rows]
    refs = [r["kik"] for r in rows]

    hyps = eval_nllb(args.model, rows, args.batch_size) if args.backend == "nllb" else eval_qwen(args.model, args.adapter, rows, args.batch_size)

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    diac_pct = 100.0 * sum(1 for h in hyps if ("ĩ" in h or "ũ" in h)) / max(1, len(hyps))
    result = {
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "n_rows": len(rows),
        "bleu": round(bleu, 2),
        "chrf++": round(chrf, 2),
        "diacritic_pct": round(diac_pct, 1),
        "samples": [{"en": rows[i]["en"], "ref": refs[i], "hyp": hyps[i]} for i in range(min(10, len(rows)))],
    }
    print(f"RESULT | {args.backend} ({args.adapter or args.model}) | BLEU={bleu:.2f} | chrF++={chrf:.2f} | diacritics={diac_pct:.1f}%")
    for s in result["samples"][:3]:
        print(f"  EN : {s['en']}\n  REF: {s['ref']}\n  HYP: {s['hyp']}\n")
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
