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
          name: Held-Out Kikuyu Test Split (300 rows, zero train overlap)
        metrics:
          - type: bleu
            name: SacreBLEU
            value: 12.43
          - type: chrf
            name: chrF++ (word_order=2)
            value: 38.74
---

# Qwen3-4B English → Kikuyu Translator (`kihahu/qwen3-4b-en-kik-mt`)

**High-rank BF16 LoRA adapter (`r=64, alpha=128`) on [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B)** for fluent, diacritic-accurate (`ĩ`, `ũ`) **English → Kikuyu (Gĩkũyũ)** machine translation — spanning modern conversational/technical Kenyan topics and classical literary prose.

- **Author:** Samuel Kihahu ([@kihahu](https://github.com/kihahu))
- **Code & Recipes:** [github.com/kihahu/kikuyu-tts](https://github.com/kihahu/kikuyu-tts)
- **License:** `Apache-2.0`
- **Companion TTS Model:** `kihahu/qwen3-tts-1.7b-kikuyu` (4.92/5 Human MOS, 24 kHz zero-shot Kikuyu TTS)

---

## Benchmark Results (300-Row Held-Out Test Set)

Evaluated on `data/en_kik_mt/test.jsonl` (strictly leak-free held-out split, zero overlap with train or validation) using `sacrebleu` BLEU and chrF++ (`word_order=2`).

| Model | License | BLEU ↑ | chrF++ ↑ | Diacritic Coverage (`ĩ`/`ũ`) ↑ |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen/Qwen3-4B` *(zero-shot base)* | `Apache-2.0` | `0.64` | `13.97` | `4.0%` |
| `facebook/nllb-200-distilled-600M` *(Meta baseline)* | `CC-BY-NC-4.0` | `3.01` | `19.70` | `53.3%` |
| **Ours: `kihahu/qwen3-4b-en-kik-mt` (`checkpoint-epoch-2`)** | **`Apache-2.0`** | **`12.43`** | **`38.74`** | **`100.0%`** |

### Highlights
- **4.13x higher BLEU** (`12.43` vs `3.01`) and **nearly 2x chrF++** (`38.74` vs `19.70`, `+19.04` points) over Meta's `facebook/nllb-200-distilled-600M`.
- **100% Kikuyu diacritic fidelity** (`ĩ`, `ũ`) vs. `53.3%` on NLLB-600M and `4.0%` on zero-shot Qwen3-4B.
- **TTS-ready output:** Automatically expands numbers into natural spoken Kikuyu words and handles both modern Kenyan prose and literary English (tested end-to-end on Shakespeare's *Hamlet* Act III, Scene 1).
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
