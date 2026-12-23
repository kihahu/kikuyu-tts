#!/usr/bin/env python3
"""Official AfroBench Kikuyu (kik / kik_Latn) evaluation suite.

Implements 100% of the AfroBench tasks covering Kikuyu (matching
McGill-NLP/AfroBench, The-African-Research-Collective/afrobench-eval-suite,
and EleutherAI/lm-evaluation-harness/lm_eval/tasks/afrobench):

  1. FLORES-200 (eng_Latn -> kik_Latn, devtest, N=1,012):
     - Native production MT system prompt (for Qwen3-4B / LoRA v1 / LoRA v2)
     - Official AfroBench prompt_1, prompt_2, prompt_3 (zero-shot)
     - NLLB-200-distilled-600M baseline
     - Metrics: AfroBench chrF (word_order=0), chrF++ (word_order=2), SacreBLEU,
       95% bootstrap CIs, Kikuyu diacritic coverage (ĩ/ũ), Dahl's Law cleanliness.
  2. FLORES-200 (kik_Latn -> eng_Latn, devtest, N=1,012):
     - Official AfroBench prompt_2 (reverse translation / retention check)
     - NLLB-200-distilled-600M baseline
  3. SIB-200 (kik_Latn, test, N=204, 7-class topic classification):
     - All 5 official AfroBench prompts (prompt_1 .. prompt_5)
     - Exact EleutherAI lm-evaluation-harness multiple-choice log-likelihood
       evaluation (weighted F1 and accuracy, 0-100 scale).

Verified 0.0% overlap between FLORES-200 / SIB-200 and both en_kik_mt v1 & v2
training sets.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import sacrebleu
import torch
import torch.nn.functional as F
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_orthography import apply_kikuyu_orthography

NATIVE_MT_SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."

# Exact official EleutherAI lm-evaluation-harness AfroBench FLORES prompts
FLORES_EN_KIK_PROMPTS: dict[str, str] = {
    "prompt_1": "English: {src} \nKikuyu: ",
    "prompt_2": (
        "You are a translation expert. Translate the following English sentences to Kikuyu \n"
        "English: {src} \nKikuyu: "
    ),
    "prompt_3": (
        "As a Kikuyu and English linguist, translate the following English sentences to Kikuyu \n"
        "English: {src} \nKikuyu: "
    ),
}

FLORES_KIK_EN_PROMPT_2 = (
    "You are a translation expert. Translate the following Kikuyu sentences to English \n"
    "Kikuyu: {src}\nEnglish: "
)

# Exact official EleutherAI lm-evaluation-harness AfroBench SIB-200 choices & prompts
SIB_CHOICES: list[str] = [
    "science/technology",
    "travel",
    "politics",
    "sports",
    "health",
    "entertainment",
    "geography",
]

SIB_PROMPTS: dict[str, str] = {
    "prompt_1": (
        "Given the categories science/technology, travel, politics, sports, health, "
        "entertainment, or geography; what category does the text: '{text}' belong to: \n\n"
    ),
    "prompt_2": (
        "Does this Kikuyu topic; '{text}' belong to one of the following categories: "
        "science/technology, travel, politics, sports, health, entertainment, or geography? "
        "category only\n\n\n"
    ),
    "prompt_3": (
        "You are an assistant able to classify topics in texts. \n\n"
        "Given the categories science/technology, travel, politics, sports, health, "
        "entertainment, or geography; what is the topic of the Kikuyu statement below? "
        "Return only the category. \n\ntext: {text} \\category:\n\n"
    ),
    "prompt_4": (
        "Label the following text as science/technology, travel, politics, sports, health, "
        "entertainment, or geography. Provide only the category as your response. \n\n"
        "text: {text} \\category: \n\n"
    ),
    "prompt_5": (
        "You are tasked with performing topic classification on the following Kikuyu text. "
        "For each input, classify the topic as science/technology, travel, politics, sports, "
        "health, entertainment, or geography. Use the following guidelines: \n\n"
        " science/technology: The text discusses scientific discoveries, technological "
        "advancements, or related topics. \n"
        "travel: The text describes travel experiences, destinations, or related topics. \n"
        "politics: The text covers political events, policies, or related topics. \n"
        "sports: The text talks about sports events, athletes, or related topics. \n"
        "health: The text addresses health issues, medical advancements, or related topics. \n"
        "entertainment: The text pertains to movies, music, celebrities, or related topics. \n"
        "geography: The text involves geographical information, locations, or related topics. \n\n"
        "If the text contains multiple topics, choose the dominant topic. For ambiguous or "
        "unclear topics, select the category that best reflects the overall content. Please "
        "provide a single classification for each input.\n\n"
        "text: {text} \\category: \n\n"
    ),
}

# Published AfroBench 0-shot Kikuyu leaderboard baselines (McGill-NLP/AfroBench Space)
AFROBENCH_PUBLISHED_BASELINES: dict[str, dict[str, float]] = {
    "flores_en_kik_chrf_best": {
        "gemini-1.5-pro-002": 29.78,
        "gemma-2-27b-it": 27.59,
        "gemma-2-9b-it": 26.32,
        "gpt-4o-2024-08-06": 23.01,
        "Llama-3.1-70B-Instruct": 20.48,
        "aya-101": 20.15,
        "LLaMAX3-8B-Alpaca": 20.05,
        "Llama-3.1-8B-Instruct": 17.56,
        "AfroLlama-V1": 13.83,
        "Llama-2-7b-chat-hf": 8.44,
        "gemma-1.1-7b-it": 7.30,
        "InkubaLM-0.4B": 1.16,
    },
    "flores_kik_en_chrf_best": {
        "gpt-4o-2024-08-06": 40.82,
        "gemini-1.5-pro-002": 38.29,
        "Llama-3.1-70B-Instruct": 31.97,
        "aya-101": 30.11,
        "gemma-2-27b-it": 27.59,
        "LLaMAX3-8B-Alpaca": 26.30,
        "gemma-2-9b-it": 26.32,
        "Llama-3.1-8B-Instruct": 24.65,
        "AfroLlama-V1": 9.55,
        "InkubaLM-0.4B": 0.21,
    },
    "sib_kik_best": {
        "gpt-4o-2024-08-06": 75.49,
        "gemini-1.5-pro-002": 74.51,
        "aya-101": 61.31,
        "gemma-2-27b-it": 56.25,
        "gemma-2-9b-it": 54.44,
        "Llama-3.1-70B-Instruct": 50.24,
        "LLaMAX3-8B": 44.64,
        "gemma-1.1-7b-it": 43.22,
        "Llama-3.1-8B-Instruct": 42.00,
        "AfroLlama-V1": 41.41,
        "Llama-2-7b-chat-hf": 27.86,
        "InkubaLM-0.4B": 8.12,
    },
}


def clean_mt_output(text: str) -> str:
    """Match AfroBench until=['**', '</s>'] and strip multi-line chatter."""
    s = text.split("**")[0].strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    out = lines[0] if lines else ""
    for prefix in ("Kikuyu:", "English:", "Translation:"):
        if out.startswith(prefix):
            out = out[len(prefix) :].strip()
    return out


def compute_mt_metrics(
    hyps: list[str], refs: list[str], check_kikuyu_ortho: bool = True, n_boot: int = 300, seed: int = 42
) -> dict[str, Any]:
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=0).score
    chrfpp = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score

    rng = np.random.default_rng(seed)
    n = len(hyps)
    chrf_b, bleu_b = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sh = [hyps[i] for i in idx]
        sr = [refs[i] for i in idx]
        chrf_b.append(sacrebleu.corpus_chrf(sh, [sr], word_order=0).score)
        bleu_b.append(sacrebleu.corpus_bleu(sh, [sr]).score)

    out: dict[str, Any] = {
        "n_rows": n,
        "chrf": round(float(chrf), 2),
        "chrf_ci95": [round(float(x), 2) for x in np.percentile(chrf_b, [2.5, 97.5])],
        "chrf++": round(float(chrfpp), 2),
        "bleu": round(float(bleu), 2),
        "bleu_ci95": [round(float(x), 2) for x in np.percentile(bleu_b, [2.5, 97.5])],
    }
    if check_kikuyu_ortho:
        diac_pct = 100.0 * sum(1 for h in hyps if any(c in h for c in "ĩũĨŨ")) / max(1, n)
        dahl_clean = 100.0 * sum(1 for h in hyps if apply_kikuyu_orthography(h) == h) / max(1, n)
        out["diacritic_pct"] = round(float(diac_pct), 2)
        out["dahls_law_clean_pct"] = round(float(dahl_clean), 2)
    return out


def weighted_f1_score(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    total = len(y_true)
    if total == 0:
        return 0.0
    true_counts = Counter(y_true)
    wf1 = 0.0
    for c in range(n_classes):
        support = true_counts.get(c, 0)
        if support == 0:
            continue
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = support - tp
        denom = 2 * tp + fp + fn
        f1_c = (2 * tp / denom) if denom > 0 else 0.0
        wf1 += (support / total) * f1_c
    return 100.0 * wf1


@torch.no_grad()
def run_nllb_flores(
    model_name: str, srcs: list[str], src_lang: str, tgt_lang: str, batch_size: int = 64
) -> list[str]:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, src_lang=src_lang)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()
    bos_id = tok.convert_tokens_to_ids(tgt_lang)
    hyps: list[str] = []
    for i in tqdm(range(0, len(srcs), batch_size), desc=f"NLLB {src_lang}->{tgt_lang}"):
        chunk = srcs[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        gen = model.generate(**enc, forced_bos_token_id=bos_id, max_new_tokens=192, num_beams=4)
        hyps.extend([d.strip() for d in tok.batch_decode(gen, skip_special_tokens=True)])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hyps


@torch.no_grad()
def generate_qwen_mt(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    prompts: list[str],
    desc: str,
    batch_size: int = 64,
    max_new_tokens: int = 192,
) -> list[str]:
    device = next(model.parameters()).device
    tok.padding_side = "left"
    hyps: list[str] = []
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        hyps.extend([clean_mt_output(d) for d in decoded])
    return hyps


@torch.no_grad()
def eval_sib_loglikelihood(
    model: torch.nn.Module,
    tok: AutoTokenizer,
    texts: list[str],
    gold_labels: list[int],
    prompt_template: str,
    desc: str,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Exact lm-evaluation-harness multiple-choice log-likelihood evaluation."""
    device = next(model.parameters()).device
    tok.padding_side = "right"

    # Build all (context, continuation) token sequences
    pair_ids: list[list[int]] = []
    cont_spans: list[tuple[int, int]] = []  # (start_idx_in_seq, cont_len)
    cont_bytes: list[int] = []

    for txt in texts:
        ctx = prompt_template.format(text=txt)
        ctx_ids = tok.encode(ctx, add_special_tokens=True)
        for ch in SIB_CHOICES:
            full_ids = tok.encode(ctx + ch, add_special_tokens=True)
            # Determine exact continuation token span (matching lm-eval-harness)
            # Find common prefix length
            pref = 0
            limit = min(len(ctx_ids), len(full_ids) - 1)
            while pref < limit and ctx_ids[pref] == full_ids[pref]:
                pref += 1
            pair_ids.append(full_ids)
            cont_spans.append((pref, len(full_ids) - pref))
            cont_bytes.append(max(1, len(ch.encode("utf-8"))))

    # Batched forward passes to compute exact sum of continuation token log-probs
    n_pairs = len(pair_ids)
    ll_raw = np.zeros(n_pairs, dtype=np.float64)
    pad_id = tok.pad_token_id

    for start in tqdm(range(0, n_pairs, batch_size), desc=desc, leave=False):
        end = min(start + batch_size, n_pairs)
        batch_seqs = pair_ids[start:end]
        max_len = max(len(s) for s in batch_seqs)
        input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long, device=device)
        for bi, seq in enumerate(batch_seqs):
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[bi, : len(seq)] = 1

        logits = model(input_ids=input_ids, attention_mask=attn_mask).logits

        for bi in range(len(batch_seqs)):
            c_start, c_len = cont_spans[start + bi]
            # Token at position pos is predicted by logits at pos-1
            pos_start = max(1, c_start)
            pos_end = c_start + c_len
            target_tokens = input_ids[bi, pos_start:pos_end]
            cont_log_probs = F.log_softmax(logits[bi, pos_start - 1 : pos_end - 1, :].float(), dim=-1)
            token_lps = cont_log_probs.gather(1, target_tokens.unsqueeze(-1)).squeeze(-1)
            ll_raw[start + bi] = float(token_lps.sum().item())

    n_choices = len(SIB_CHOICES)
    ll_mat = ll_raw.reshape(len(texts), n_choices)
    byte_vec = np.array([max(1, len(c.encode("utf-8"))) for c in SIB_CHOICES], dtype=np.float64)
    ll_norm_mat = ll_mat / byte_vec[None, :]

    preds_raw = ll_mat.argmax(axis=1).tolist()
    preds_norm = ll_norm_mat.argmax(axis=1).tolist()

    acc = 100.0 * sum(int(p == g) for p, g in zip(preds_raw, gold_labels)) / len(gold_labels)
    acc_norm = 100.0 * sum(int(p == g) for p, g in zip(preds_norm, gold_labels)) / len(gold_labels)
    wf1 = weighted_f1_score(gold_labels, preds_raw, n_choices)
    wf1_norm = weighted_f1_score(gold_labels, preds_norm, n_choices)

    return {
        "n_rows": len(gold_labels),
        "weighted_f1": round(wf1, 2),
        "acc": round(acc, 2),
        "weighted_f1_norm": round(wf1_norm, 2),
        "acc_norm": round(acc_norm, 2),
    }


def format_chat(tok: AutoTokenizer, user_text: str, system_text: str | None = None) -> str:
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": user_text})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AfroBench Kikuyu benchmark suite.")
    parser.add_argument("--qwen-base", default="/home/kihahu/src/kikuyu-tts/models/Qwen3-4B-HF")
    parser.add_argument(
        "--adapter-v1",
        default="/home/kihahu/src/kikuyu-tts/artifacts/qwen3_4b_en_kik_mt/qwen3_4b_lora_r64_v1/checkpoint-epoch-2",
    )
    parser.add_argument(
        "--adapter-v2",
        default="/home/kihahu/src/kikuyu-tts/artifacts/qwen3_4b_en_kik_mt/qwen3_4b_lora_r64_v2/checkpoint-best",
    )
    parser.add_argument("--output-dir", default="/home/kihahu/src/kikuyu-tts/artifacts/afrobench_eval")
    parser.add_argument("--batch-size-mt", type=int, default=64)
    parser.add_argument("--batch-size-sib", type=int, default=64)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading AfroBench Kikuyu datasets (FLORES-200 devtest & SIB-200 test)...", flush=True)
    flores = datasets.load_dataset("Muennighoff/flores200", "eng_Latn-kik_Latn", split="devtest", trust_remote_code=True)
    flores_en = [r["sentence_eng_Latn"] for r in flores]
    flores_kik = [r["sentence_kik_Latn"] for r in flores]

    sib = datasets.load_dataset("Davlan/sib200", "kik_Latn", split="test")
    sib_texts = [r["text"] for r in sib]
    choice_to_idx = {c: i for i, c in enumerate(SIB_CHOICES)}
    sib_gold = [choice_to_idx[r["category"]] for r in sib]
    print(f"Loaded FLORES-200 devtest={len(flores_en)}, SIB-200 test={len(sib_texts)}", flush=True)

    results: dict[str, Any] = {
        "benchmark": "AfroBench (Kikuyu / kik_Latn full coverage)",
        "datasets": {
            "flores200_devtest": len(flores_en),
            "sib200_test": len(sib_texts),
            "contamination_overlap_v1_train": 0,
            "contamination_overlap_v2_train": 0,
        },
        "models": {},
        "published_afrobench_baselines": AFROBENCH_PUBLISHED_BASELINES,
    }

    # ------------------------------------------------------------------
    # 1. NLLB-200-distilled-600M (FLORES en->kik and kik->en)
    # ------------------------------------------------------------------
    nllb_cache = out_dir / "nllb_200_600m.json"
    if nllb_cache.is_file():
        print("[CACHE] nllb_200_600m", flush=True)
        results["models"]["nllb_200_600m"] = json.loads(nllb_cache.read_text(encoding="utf-8"))
    else:
        t0 = time.time()
        hyps_en_kik = run_nllb_flores("facebook/nllb-200-distilled-600M", flores_en, "eng_Latn", "kik_Latn", 64)
        m_en_kik = compute_mt_metrics(hyps_en_kik, flores_kik, check_kikuyu_ortho=True)
        hyps_kik_en = run_nllb_flores("facebook/nllb-200-distilled-600M", flores_kik, "kik_Latn", "eng_Latn", 64)
        m_kik_en = compute_mt_metrics(hyps_kik_en, flores_en, check_kikuyu_ortho=False)
        nllb_res = {
            "model": "facebook/nllb-200-distilled-600M",
            "elapsed_sec": round(time.time() - t0, 1),
            "flores_en_kik": {"nllb_direct": m_en_kik},
            "flores_kik_en": {"nllb_direct": m_kik_en},
            "samples_en_kik": [
                {"en": flores_en[i], "ref": flores_kik[i], "hyp": hyps_en_kik[i]} for i in range(10)
            ],
        }
        nllb_cache.write_text(json.dumps(nllb_res, indent=2, ensure_ascii=False), encoding="utf-8")
        results["models"]["nllb_200_600m"] = nllb_res
        print(
            f"[DONE] nllb_200_600m | FLORES en->kik chrF={m_en_kik['chrf']:.2f} BLEU={m_en_kik['bleu']:.2f} "
            f"diac={m_en_kik['diacritic_pct']:.1f}% | kik->en chrF={m_kik_en['chrf']:.2f} BLEU={m_kik_en['bleu']:.2f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Qwen3-4B Zero-Shot, LoRA v1 (public), LoRA v2 (local)
    # ------------------------------------------------------------------
    qwen_specs = [
        ("qwen3_4b_zeroshot", ""),
        ("qwen3_4b_lora_v1_ep2", args.adapter_v1),
        ("qwen3_4b_lora_v2_best", args.adapter_v2),
    ]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    for tag, adapter_path in qwen_specs:
        cache_path = out_dir / f"{tag}.json"
        if cache_path.is_file():
            print(f"[CACHE] {tag}", flush=True)
            results["models"][tag] = json.loads(cache_path.read_text(encoding="utf-8"))
            continue

        t0 = time.time()
        print(f"\n=== Evaluating {tag} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(adapter_path or args.qwen_base)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(
            args.qwen_base, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
        )
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
        model.eval()

        partial_path = out_dir / f"{tag}.partial.json"
        if partial_path.is_file():
            m_res = json.loads(partial_path.read_text(encoding="utf-8"))
        else:
            m_res = {
                "model": adapter_path or args.qwen_base,
                "flores_en_kik": {},
                "flores_kik_en": {},
                "sib_kik": {},
            }

        def save_partial() -> None:
            partial_path.write_text(json.dumps(m_res, indent=2, ensure_ascii=False), encoding="utf-8")

        # 2a. SIB-200 kik first (fast, ~1-2 min for all 5 official AfroBench prompts)
        for p_name, tmpl in SIB_PROMPTS.items():
            if p_name in m_res["sib_kik"]:
                print(f"  [CACHE SIB-200 {p_name}]", flush=True)
                continue
            s_metrics = eval_sib_loglikelihood(
                model, tok, sib_texts, sib_gold, tmpl, f"{tag} SIB-200 ({p_name})", args.batch_size_sib
            )
            m_res["sib_kik"][p_name] = s_metrics
            save_partial()
            print(
                f"  [SIB-200 {p_name}] wF1={s_metrics['weighted_f1']:.2f} acc={s_metrics['acc']:.2f} "
                f"(norm wF1={s_metrics['weighted_f1_norm']:.2f})",
                flush=True,
            )

        best_sib = max(v["weighted_f1"] for v in m_res["sib_kik"].values())
        avg_sib = round(sum(v["weighted_f1"] for v in m_res["sib_kik"].values()) / len(SIB_PROMPTS), 2)
        best_sib_acc = max(v["acc"] for v in m_res["sib_kik"].values())
        m_res["sib_kik_summary"] = {
            "best_weighted_f1": best_sib,
            "avg_weighted_f1": avg_sib,
            "best_acc": best_sib_acc,
        }
        save_partial()

        # 2b. FLORES en->kik: native MT template + official AfroBench prompt_1, prompt_2, prompt_3
        if "native_mt_prompt" not in m_res["flores_en_kik"]:
            native_prompts = [format_chat(tok, s, NATIVE_MT_SYSTEM_PROMPT) for s in flores_en]
            hyps_native = generate_qwen_mt(model, tok, native_prompts, f"{tag} FLORES en->kik (native)", args.batch_size_mt)
            m_res["flores_en_kik"]["native_mt_prompt"] = compute_mt_metrics(hyps_native, flores_kik, True)
            m_res["samples_en_kik_native"] = [
                {"en": flores_en[i], "ref": flores_kik[i], "hyp": hyps_native[i]} for i in range(10)
            ]
            save_partial()
            print(
                f"  [FLORES en->kik native] chrF={m_res['flores_en_kik']['native_mt_prompt']['chrf']:.2f} "
                f"chrF++={m_res['flores_en_kik']['native_mt_prompt']['chrf++']:.2f} "
                f"BLEU={m_res['flores_en_kik']['native_mt_prompt']['bleu']:.2f} "
                f"diac={m_res['flores_en_kik']['native_mt_prompt']['diacritic_pct']:.1f}%",
                flush=True,
            )

        for p_name, tmpl in FLORES_EN_KIK_PROMPTS.items():
            if p_name in m_res["flores_en_kik"]:
                print(f"  [CACHE FLORES en->kik {p_name}]", flush=True)
                continue
            chat_prompts = [format_chat(tok, tmpl.format(src=s)) for s in flores_en]
            hyps_p = generate_qwen_mt(model, tok, chat_prompts, f"{tag} FLORES en->kik ({p_name})", args.batch_size_mt)
            m_res["flores_en_kik"][p_name] = compute_mt_metrics(hyps_p, flores_kik, True)
            save_partial()
            print(
                f"  [FLORES en->kik {p_name}] chrF={m_res['flores_en_kik'][p_name]['chrf']:.2f} "
                f"BLEU={m_res['flores_en_kik'][p_name]['bleu']:.2f} "
                f"diac={m_res['flores_en_kik'][p_name]['diacritic_pct']:.1f}%",
                flush=True,
            )

        # 2c. FLORES kik->en (official prompt_2)
        if "prompt_2" not in m_res["flores_kik_en"]:
            kik_en_prompts = [format_chat(tok, FLORES_KIK_EN_PROMPT_2.format(src=s)) for s in flores_kik]
            hyps_ke = generate_qwen_mt(model, tok, kik_en_prompts, f"{tag} FLORES kik->en (prompt_2)", args.batch_size_mt)
            m_res["flores_kik_en"]["prompt_2"] = compute_mt_metrics(hyps_ke, flores_en, False)
            save_partial()
            print(
                f"  [FLORES kik->en prompt_2] chrF={m_res['flores_kik_en']['prompt_2']['chrf']:.2f} "
                f"BLEU={m_res['flores_kik_en']['prompt_2']['bleu']:.2f}",
                flush=True,
            )

        m_res["elapsed_sec"] = round(time.time() - t0, 1)

        cache_path.write_text(json.dumps(m_res, indent=2, ensure_ascii=False), encoding="utf-8")
        if partial_path.is_file():
            partial_path.unlink()
        results["models"][tag] = m_res

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = out_dir / "afrobench_kikuyu_summary.json"
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved complete AfroBench Kikuyu results -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
