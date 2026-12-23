---
language:
  - en
  - ki
license: apache-2.0
pipeline_tag: translation
library_name: peft
base_model: Qwen/Qwen3-4B
datasets:
  - MCAA1-MSU/anv_data_ke
  - KnoxDevelopers/english_kikuyu_sentence_pair_dataset
tags:
  - translation
  - machine-translation
  - kikuyu
  - gikuyu
  - african-languages
  - kenya
  - qwen3
  - lora
  - peft
model-index:
  - name: qwen3-4b-en-kik-mt
    results:
      - task:
          type: translation
          name: English to Kikuyu Translation
        dataset:
          type: custom
          name: Full Held-Out Kikuyu Test Split (4,299 rows, zero train overlap)
        metrics:
          - type: bleu
            name: SacreBLEU
            value: 20.18
          - type: chrf
            name: chrF++ (word_order=2)
            value: 47.38
      - task:
          type: translation
          name: AfroBench FLORES-200 (eng_Latn -> kik_Latn, devtest, N=1,012)
        dataset:
          type: Muennighoff/flores200
          name: FLORES-200 devtest (eng_Latn-kik_Latn, 0% train overlap)
        metrics:
          - type: chrf
            name: AfroBench chrF (official prompt_3)
            value: 38.67
          - type: bleu
            name: SacreBLEU (official prompt_3)
            value: 10.70
---

# Qwen3-4B English → Kikuyu Translator (`kihahu/qwen3-4b-en-kik-mt`)

**High-rank BF16 LoRA adapter (`r=64, alpha=128`) on [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B)** for fluent, diacritic-accurate (`ĩ`, `ũ`) **English → Kikuyu (Gĩkũyũ)** machine translation — spanning modern conversational/technical Kenyan topics and classical literary prose.

- **Author:** Samuel Kihahu ([@kihahu](https://github.com/kihahu))
- **Preprint (Zenodo):** [zenodo.org/records/25572146](https://zenodo.org/records/25572146)
- **Code & Logged Benchmarks:** [github.com/kihahu/kikuyu-tts](https://github.com/kihahu/kikuyu-tts)
- **License:** `Apache-2.0`
- **Companion TTS Model:** [`kihahu/qwen3-tts-1.7b-kikuyu`](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu) (`24 kHz` zero-shot Kikuyu TTS; `4.92/5.00` initial blind single-listener native check, `n=1`, 12 prompts)

---

## Benchmark Results

### 1. Full Held-Out Test Set (`N = 4,299` Pairs, Zero Train Overlap)

Evaluated on the complete `data/en_kik_mt/test.jsonl` (`4,299` deduplicated pairs, zero overlap with train or validation) using `sacrebleu` BLEU and chrF++ (`word_order=2`) with 95% bootstrap CIs. *(An earlier preliminary 300-sentence subset reported `12.43` BLEU vs. `3.01` for NLLB-600M; the table below reflects the complete 4,299-pair split.)*

| Model | License | BLEU ↑ (95% CI) | chrF++ ↑ (95% CI) | Diacritic Coverage (`ĩ`/`ũ`) ↑ | Dahl's Law Clean ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-4B` *(zero-shot base)* | `Apache-2.0` | `0.50` `[0.40, 0.60]` | `11.33` `[11.15, 11.51]` | `3.37%` | `99.93%` |
| `facebook/nllb-200-distilled-600M` *(Meta baseline)* | `CC-BY-NC-4.0` | `7.06` `[6.59, 7.56]` | `25.45` `[24.89, 25.99]` | `52.73%` | `99.84%` |
| **Ours: `kihahu/qwen3-4b-en-kik-mt` (`v1`, `checkpoint-epoch-2`)** | **`Apache-2.0`** | **`20.18`** `[19.49, 20.93]` | **`47.38`** `[46.91, 47.89]` | **`99.98%`** | **`99.84%`** |

### 2. External Zero-Overlap AfroBench Kikuyu Evaluation (`FLORES-200` & `SIB-200`)

Evaluated on **100% of AfroBench's Kikuyu tasks** (`FLORES-200 devtest`, `N=1,012` Wikipedia/Wikinews/Wikivoyage sentences; `SIB-200 test`, `N=204`, 7-class topic classification across all 5 official prompts), verified **0.0% overlap** with training data:

| Model | Params | FLORES `en→kik` chrF ↑ | FLORES BLEU ↑ | Diacritics ↑ | SIB-200 Best wF1 ↑ (5-Prompt Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Gemini-1.5-Pro-002` *(AfroBench #1 LLM)* | Frontier | `29.78` | — | — | `74.51` |
| `Gemma-2-27B-IT` *(AfroBench published)* | 27B | `27.59` | — | — | `56.25` |
| `GPT-4o` *(AfroBench published)* | Frontier | `23.01` | — | — | `75.49` |
| `Llama-3.1-70B-Instruct` *(AfroBench published)* | 70B | `20.48` | — | — | `50.24` |
| `AfroLlama-V1` *(AfroBench published)* | 8B | `13.83` | — | — | `41.41` |
| `facebook/nllb-200-distilled-600M` *(local eval)* | 0.6B | `37.39` `[36.54, 38.17]` | `10.15` | `99.6%` | — |
| `Qwen/Qwen3-4B` *(zero-shot)* | 4B | `12.17` `[11.68, 12.56]` | `0.79` | `0.0%` | `39.96` (`22.55`) |
| **Ours: `kihahu/qwen3-4b-en-kik-mt` (`v1`, official `prompt_3`)** | **4B** | **`38.67`** `[37.95, 39.45]` | **`10.70`** | **`99.9%`** | **`40.68`** (`26.85`) |

*(Using our native MT system prompt, `v1` reaches `38.77` chrF / `10.82` BLEU on FLORES-200. Note: because this adapter is trained unidirectionally for `EN → Kikuyu`, reverse `Kikuyu → EN` FLORES chrF is `18.73` vs. `23.63` for base `Qwen3-4B`.)*

### Highlights
- **2.86× higher BLEU** (`20.18` vs. `7.06`) and **`+21.93` chrF++** (`47.38` vs. `25.45`) over Meta `facebook/nllb-200-distilled-600M` across all `4,299` held-out pairs.
- **Beats Meta NLLB-600M and all published AfroBench Kikuyu LLMs** on zero-overlap `FLORES-200` (`38.67` chrF on official `prompt_3`, `+8.89` over `Gemini-1.5-Pro` and `+15.66` over `GPT-4o`) while improving zero-shot `SIB-200` NLU (`22.55 → 26.85` 5-prompt mean wF1).
- **99.9–99.98% Kikuyu diacritic fidelity** (`ĩ`, `ũ`) across both conversational and formal encyclopedic text (vs. `52.73%` for NLLB-600M on conversational/modern text and `3.37%` for zero-shot Qwen3-4B).
- **Zero thinking-token overhead:** Trained with `enable_thinking=False` and assistant-only loss masking for fast, direct single-pass translation.

---

## Training Data & Recipe

- **Parallel training corpus (`72,385` leak-free pairs):**
  - `42,418` modern conversational/Kenyan pairs from African Next Voices (`MCAA1-MSU/anv_data_ke` / `Anv-ke/kikuyu`).
  - `29,967` classical/literary pairs from `KnoxDevelopers/english_kikuyu_sentence_pair_dataset`.
- **Held-out splits:** `3,337` validation pairs, `4,299` test pairs (deduplicated against train).
- **LoRA configuration:** `r=64`, `alpha=128`, `dropout=0.05` across all attention and MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` — `132M` trainable params, `3.18%` of base).
- **Optimization:** Trained on an NVIDIA CUDA GPU in BF16 SDPA, AdamW (`lr=2e-4`, cosine schedule, `3%` warmup), effective batch size `64`, length-bucketed batching, 2 epochs (`2,262` steps), final `val_loss = 0.8870` (down from `6.90` zero-shot).
- **Inference requirements:** NVIDIA CUDA GPU with ~10–12 GB VRAM in BF16 (or ~4–6 GB quantized).

---

## Quickstart Usage

```bash
pip install transformers peft torch
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3-4B"
ADAPTER = "kihahu/qwen3-4b-en-kik-mt"
SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."

tokenizer = AutoTokenizer.from_pretrained(ADAPTER)
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="auto",
)
model = PeftModel.from_pretrained(base, ADAPTER).eval()

def translate_en_to_kik(text: str) -> str:
    prompt = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.08,
        )
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

print(translate_en_to_kik("Good morning, I am glad to hear this news."))
```

---

## Citation

```bibtex
@misc{kihahu2026qwen3enkikmt,
  author       = {Kihahu, Samuel},
  title        = {Qwen3-4B English-to-Kikuyu Machine Translation (LoRA)},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/kihahu/qwen3-4b-en-kik-mt}},
  note         = {Code and recipes: \url{https://github.com/kihahu/kikuyu-tts}}
}
```
