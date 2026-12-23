# Kikuyu Voice & Translation AI (`kikuyu-tts`)

[![Preprint on Zenodo](https://img.shields.io/badge/Zenodo-Preprint-024DAD?style=for-the-badge)](https://zenodo.org/records/25572146)
[![TTS Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-qwen3--tts--1.7b--kikuyu-FFD21E?style=for-the-badge)](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu)
[![MT Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-qwen3--4b--en--kik--mt-FFD21E?style=for-the-badge)](https://huggingface.co/kihahu/qwen3-4b-en-kik-mt)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache--2.0-blue?style=for-the-badge)](NOTICE)

**Open-source 24 kHz zero-shot voice-cloning Kikuyu (Gĩkũyũ) Text-to-Speech + English → Kikuyu Machine Translation (`2.86×`–`2.98×` Meta NLLB BLEU on 4,299 pairs; `38.67`–`39.42` chrF on AfroBench `FLORES-200`) + End-to-End Animated Kikuyu Storybook Pipeline.**

- **Author:** Samuel Kihahu ([@kihahu](https://github.com/kihahu))
- **Preprint & Logged Results:** [Zenodo Preprint](https://zenodo.org/records/25572146) · [Compiled PDF](paper/main.pdf) · [Logged Benchmark JSONs](results/)
- **Public Pretrained Models (Apache-2.0):**
  - **Speech Synthesis (TTS):** [`kihahu/qwen3-tts-1.7b-kikuyu`](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu) — fine-tuned from `Qwen/Qwen3-TTS-12Hz-1.7B-Base` on 72.8h (48,780 clips, 322 speakers) of Kikuyu speech.
  - **Translation (EN → Kikuyu MT):** [`kihahu/qwen3-4b-en-kik-mt`](https://huggingface.co/kihahu/qwen3-4b-en-kik-mt) — BF16 LoRA (`r=64, alpha=128`) on `Qwen/Qwen3-4B` trained on 72,385 leak-free parallel pairs.
- **Full Hugging Face Model Cards:** [TTS Model Card](docs/model_card_qwen3_tts_1p7b_kikuyu.md) · [MT Model Card](docs/model_card_qwen3_4b_en_kik_mt.md)

---

## Audio Samples (Numbers & Storytelling Showcase)

> **Interactive inline audio players** are available directly on the [Hugging Face TTS model page](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu#audio-samples-listen-directly), and the exact WAV files are mirrored in [`samples/`](samples/).

### 1. Number Pronunciation Comparison (`2026`)
> **Input text:** *"Mwaka wa 2026 nĩ watũheire mawĩra maingĩ na kĩĩko kĩa kũrutana."*
> **Normalized (`scripts/kikuyu_numbers.py`):** *"Mwaka wa ngiri igĩrĩ na mĩrongo ĩĩrĩ na ithathatũ nĩ watũheire mawĩra maingĩ na kĩĩko kĩa kũrutana."*

| Model / Voice | Audio File | Notes |
| :--- | :--- | :--- |
| **`facebook/mms-tts-kik`** *(Meta baseline)* | [Listen / Download WAV](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p10_meta_mms_base.wav) · [`samples/`](samples/p10_meta_mms_base.wav) | Fails to pronounce `2026` (`1/5` MOS) |
| **Ours — Flagship Male (`Qwen3-TTS-1.7B` + `kikuyu_numbers.py`)** | [Listen / Download WAV](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p10_qwen3_tts_kikuyu_male1_numbers.wav) · [`samples/`](samples/p10_qwen3_tts_kikuyu_male1_numbers.wav) | Natural deep Kikuyu voice, full Kikuyu numeral pronunciation |
| **Ours — Studio Female (`Qwen3-TTS-1.7B` + `kikuyu_numbers.py`)** | [Listen / Download WAV](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p10_qwen3_tts_kikuyu_female1_numbers.wav) · [`samples/`](samples/p10_qwen3_tts_kikuyu_female1_numbers.wav) | Crisp studio clarity (`5/5` MOS) |

### 2. Storytelling & Conversational Samples

| Sample | Kikuyu Text | Audio File |
| :--- | :--- | :--- |
| **Storytelling (*Ngũrũ na Mbũkũ*, Flagship Male)** | *"Tene mũno mũtitũ-inĩ mũhoreri na mũruru, nĩ gwatũũraga mbũkũ ĩmwe yarĩ na ihenya mũno..."* | [Listen / Download WAV](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/nguru_na_mbuku_opening_male1.wav) · [`samples/`](samples/nguru_na_mbuku_opening_male1.wav) |
| **Conversational (`p08`, Studio Female)** | *"Maitũ nĩarugire irio cia igũrũ rĩa meza na ciana igĩkena mũno."* | [Listen / Download WAV](https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p08_qwen3_tts_kikuyu_conversational.wav) · [`samples/`](samples/p08_qwen3_tts_kikuyu_conversational.wav) |

*(Demo audio clips were synthesized using cleaned studio reference prompts from `google/WaxalNLP` (`CC-BY-SA-4.0`); the released model weights themselves are `Apache-2.0`.)*

---

## Verified Benchmarks

### 1. Kikuyu Text-to-Speech vs. Meta `facebook/mms-tts-kik`
Evaluated on a 12-prompt Kikuyu suite (`data/eval/kikuyu_prompts.txt`) using independent round-trip Kikuyu ASR (`facebook/mms-1b-all`, `target_lang="kik"`) and an initial blind single-evaluator native-speaker listening check (`n=1` native Kikuyu speaker, 12 prompts, 1–5 scale, without a hidden human anchor), plus our expanded `N=200` unseen-speaker benchmark (`results/arxiv_tts_200_summary.json`) and independent non-MMS ASR storybook verification (`W2V-BERT 2.0` & `Whisper-Small`, `results/independent_asr_story_ablation.json`).

| Model | Architecture | Sample Rate | License | Native Check (`n=1`, 12p) ↑ | `ex-p10` WER ↓ | `ex-p10` CER ↓ | EOS % ↑ | Mean Dur | Pace (Ch/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`facebook/mms-tts-kik`** *(Meta baseline)* | VITS (36M) | 16 kHz | `CC-BY-NC-4.0` | `3.08 / 5` | `37.47%` | `6.35%` | `100%` | `4.23s` | `12.1` |
| **Ours (`checkpoint-step-1000`, raw studio ref)** | **Qwen3-TTS 1.7B** | **24 kHz** | **`Apache-2.0`** | `4.00 / 5` | `30.32%` | **`4.72%`** | **`100%`** | `6.18s` | `8.2` |
| **Ours (`checkpoint-step-1000`, clean ref + numnorm + click-strip)** | **Qwen3-TTS 1.7B** | **24 kHz** | **`Apache-2.0`** | **`4.92 / 5`** | **`28.38%`** | `6.36%` | **`100%`** | **`3.85s`** | **`13.7`** |

- **+1.84 in blind single-listener native check** (`3.08 → 4.92 / 5.00` — eleven `5`s and one `4` across 12 prompts; `n=1`, no hidden human anchor).
- **-24.3% relative Word Error Rate** vs. Meta `facebook/mms-tts-kik` (`37.47% → 28.38%`).
- **Why `ex-p10`?** Prompt `p10` contains `"2026"`. Our deterministic `scripts/kikuyu_numbers.py` speaks full Kikuyu numerals (`5/5` vs. `1/5` on Meta MMS), while raw ASR compares spoken words against ASCII digits `"2026"`. `ex-p10` isolates pure pronunciation accuracy across the other 11 prompts.

### 2. English → Kikuyu Machine Translation & AfroBench Kikuyu Validation
Evaluated on the full `4,299`-pair held-out test set (`results/arxiv_mt_full_4299_summary.json`, zero train/val overlap) and external zero-overlap **AfroBench** (`FLORES-200 devtest` `N=1,012` & `SIB-200 test` `N=204`, `results/afrobench_kikuyu_summary.json`):

| Model | License | 4,299-Pair BLEU ↑ | 4,299-Pair chrF++ ↑ | 4,299 Diacritics ↑ | AfroBench FLORES chrF ↑ | AfroBench SIB-200 Best wF1 ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-4B` *(zero-shot base)* | `Apache-2.0` | `0.50` | `11.33` | `3.37%` | `12.17` `[11.68, 12.56]` | `39.96` |
| `facebook/nllb-200-distilled-600M` *(Meta)* | `CC-BY-NC-4.0` | `7.06` | `25.45` | `52.73%` | `37.39` `[36.54, 38.17]` | — |
| **Public [`kihahu/qwen3-4b-en-kik-mt`](https://huggingface.co/kihahu/qwen3-4b-en-kik-mt) (`v1`, 72k)** | **`Apache-2.0`** | **`20.18`** | **`47.38`** | **`99.98%`** | **`38.67`** `[37.95, 39.45]` | **`40.68`** |
| *Local `v2` recipe (`164k` pairs, see paper)* | *Private weights / open recipe* | *`21.05`* | *`48.22`* | *`99.95%`* | *`39.42` `[38.75, 40.06]`* | *`44.51`* |

- **2.86×–2.98× Meta NLLB BLEU** on `4,299` held-out pairs and **beats Meta NLLB-600M and all published AfroBench Kikuyu LLMs** (`Gemini-1.5-Pro` `29.78`, `Gemma-2-27B` `27.59`, `GPT-4o` `23.01`) on external zero-overlap `FLORES-200` (`v2` 95% CI non-overlapping with NLLB).

---

## Key Engineering Breakthroughs

### 4 Consolidated Upstream `Qwen3-TTS` SFT Fixes (`scripts/train_qwen3_tts_kikuyu.py`)
To make upstream `Qwen3-TTS-12Hz-1.7B-Base` fine-tuning viable outside its pretrained languages, we consolidated and applied fixes for four alignment bugs previously tracked in community issues (`#371`, `#406`) and PRs (`#188`, `#278`, `#399`, still unmerged in upstream `main`), empirically quantifying their impact:
1. Applied `model.talker.text_projection(...)` to text embeddings before combining with codec embeddings.
2. Removed double-shifting on Causal LM labels (`ForCausalLMLoss` already shifts internally).
3. Fixed the off-by-one `past_hidden` alignment (`hidden_states[:, :-1, :][codec_mask[:, 1:]]`) passed into the sub-talker.
4. Replaced double-shifted loss inside `code_predictor.forward_finetune()` with unshifted cross-entropy over `talker_codec_ids[:, 1:]`.

These four fixes dropped Step-0 loss from **`14.31 → 3.72`**, turning unintelligible output (`CER > 200%`, `66.7%` EOS) into **`4.7–6.4%` CER** with **`100%` EOS** and preserved zero-shot voice cloning.

### Production Audio & Storytelling Pipeline
- **Deterministic Kikuyu Number Normalizer:** [`scripts/kikuyu_numbers.py`](scripts/kikuyu_numbers.py) converts arbitrary integers and years into natural spoken Kikuyu words.
- **Edge-Click Cleanup & Pacing Guard:** `strip_isolated_edge_clicks()` in [`scripts/eval_qwen3_checkpoint.py`](scripts/eval_qwen3_checkpoint.py) + automatic pace/EOS retry guard & uniform `0.125 RMS` leveling in [`scripts/synthesize_storybook_solo.py`](scripts/synthesize_storybook_solo.py).
- **End-to-End Animated Kikuyu Storybooks:** [`scripts/render_kikuyu_storybook_video.py`](scripts/render_kikuyu_storybook_video.py) produces 1280×720 HD 30fps MP4s with spoken Kikuyu title card intros, smooth Ken Burns motion, crossfades, and crisp Unicode `ĩ`/`ũ` bilingual subtitles.

| *Ngũrũ na Mbũkũ* (The Tortoise and the Hare) | *Mũrũthi na Mbĩa* (The Lion and the Mouse) |
| :---: | :---: |
| ![Ngũrũ na Mbũkũ preview](samples/preview_nguru_na_mbuku.jpg) | ![Mũrũthi na Mbĩa preview](samples/preview_muruthi_na_mbia.jpg) |

---

## Quickstart

### 1. Kikuyu TTS Inference (`kihahu/qwen3-tts-1.7b-kikuyu`)
Requires an NVIDIA CUDA GPU (~6–8 GB VRAM in BF16).

```bash
pip install qwen-tts soundfile torch
```

```python
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
from scripts.kikuyu_numbers import normalize_kikuyu_numbers

model = Qwen3TTSModel.from_pretrained(
    "kihahu/qwen3-tts-1.7b-kikuyu",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="cuda:0",
)

# Pass any clean 3-10s 24kHz mono studio reference voice clip
voice_prompt = model.create_voice_clone_prompt(
    ref_audio="path/to/clean_reference_voice.wav",
    x_vector_only_mode=True,
)

text = normalize_kikuyu_numbers("Mwaka wa 2026 nĩ watũheire mawĩra maingĩ na kĩĩko kĩa kũrutana.")
wavs, sr = model.generate_voice_clone(
    text=text,
    language="Auto",
    voice_clone_prompt=voice_prompt,
    non_streaming_mode=True,
    max_new_tokens=300,
    temperature=0.65,
    top_p=0.85,
    repetition_penalty=1.08,
)
sf.write("kikuyu_sample.wav", wavs[0], sr)
```

### 2. English → Kikuyu Translation (`kihahu/qwen3-4b-en-kik-mt`)
Requires an NVIDIA CUDA GPU (~10–12 GB VRAM in BF16, or ~4–6 GB quantized).

```bash
pip install transformers peft torch
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."
tok = AutoTokenizer.from_pretrained("kihahu/qwen3-4b-en-kik-mt")
base = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map="auto"
)
model = PeftModel.from_pretrained(base, "kihahu/qwen3-4b-en-kik-mt").eval()

prompt = tok.apply_chat_template(
    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Good morning, how are you?"}],
    tokenize=False, add_generation_prompt=True, enable_thinking=False,
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False, temperature=None, top_p=None, top_k=None)
print(tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip())
```

---

## Repository Guide

| Script | Purpose |
| :--- | :--- |
| [`scripts/prepare_qwen3_tts_kikuyu.py`](scripts/prepare_qwen3_tts_kikuyu.py) | Encode Kikuyu speech datasets into 12 Hz discrete codec tokens |
| [`scripts/train_qwen3_tts_kikuyu.py`](scripts/train_qwen3_tts_kikuyu.py) | BF16 SDPA fine-tuning of `Qwen3-TTS-1.7B` with all 4 upstream SFT fixes |
| [`scripts/eval_qwen3_checkpoint.py`](scripts/eval_qwen3_checkpoint.py) | Synthesize eval prompts with number normalization & edge-click stripping |
| [`scripts/score_manifest_asr.py`](scripts/score_manifest_asr.py) | Round-trip MMS-1B Kikuyu ASR evaluation (CER, WER, EOS%, pacing) |
| [`scripts/kikuyu_numbers.py`](scripts/kikuyu_numbers.py) | Deterministic integer/year → Kikuyu words normalizer |
| [`scripts/prepare_en_kik_mt.py`](scripts/prepare_en_kik_mt.py) | Build leak-free 72k EN→Kikuyu parallel corpus |
| [`scripts/train_qwen3_en_kik_mt.py`](scripts/train_qwen3_en_kik_mt.py) | Length-bucketed BF16 LoRA (`r=64`) training for `Qwen3-4B` MT |
| [`scripts/eval_en_kik_mt.py`](scripts/eval_en_kik_mt.py) | SacreBLEU, chrF++, and diacritic% benchmark (`Qwen3` & `NLLB`) |
| [`scripts/synthesize_storybook_solo.py`](scripts/synthesize_storybook_solo.py) | Solo storyteller synthesis with spoken Kikuyu title card & EOS retry guard |
| [`scripts/render_kikuyu_storybook_video.py`](scripts/render_kikuyu_storybook_video.py) | Render 720p 30fps animated Kikuyu storybooks with bilingual subtitles |
| [`scripts/publish_to_hf.py`](scripts/publish_to_hf.py) | Reproducible Hugging Face Hub release uploader |

*(Legacy MMS-VITS and MMS-ASR experiments remain preserved in `configs/` and `scripts/bootstrap_*` / `scripts/train_mms_asr_kik.py`.)*

---

## Licensing, Attribution & Citation

- **Model weights & code:** Released under **`Apache-2.0`** (see [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff)).
- **Upstream base models:** `Qwen/Qwen3-TTS-12Hz-1.7B-Base` and `Qwen/Qwen3-4B` (`Apache-2.0`).
- **Datasets:** African Next Voices Kenya Kikuyu (`MCAA1-MSU/anv_data_ke` / `karanjaxyz/kikuyu-tts-filtered`, `CC-BY-4.0`) and `KnoxDevelopers/english_kikuyu_sentence_pair_dataset`. Optional studio evaluation voice prompts derived from `google/WaxalNLP` (`CC-BY-SA-4.0`, kept separate from the model weights).

```bibtex
@misc{kihahu2026qwen3ttskikuyu,
  author       = {Kihahu, Samuel},
  title        = {Kikuyu Voice & Translation AI: Qwen3-TTS-1.7B Kikuyu and Qwen3-4B EN-Kikuyu MT},
  year         = {2026},
  publisher    = {GitHub / Hugging Face},
  howpublished = {\url{https://github.com/kihahu/kikuyu-tts}}
}
```
