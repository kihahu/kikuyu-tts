---
language:
  - ki
license: apache-2.0
pipeline_tag: text-to-speech
library_name: qwen-tts
base_model: Qwen/Qwen3-TTS-12Hz-1.7B-Base
datasets:
  - karanjaxyz/kikuyu-tts-filtered
  - MCAA1-MSU/anv_data_ke
tags:
  - text-to-speech
  - tts
  - kikuyu
  - gikuyu
  - african-languages
  - kenya
  - qwen3-tts
  - voice-cloning
  - 24khz
model-index:
  - name: qwen3-tts-1.7b-kikuyu
    results:
      - task:
          type: text-to-speech
          name: Kikuyu Text-to-Speech
        dataset:
          type: custom
          name: Kikuyu 12-Prompt Evaluation Suite (ex-p10 / All)
        metrics:
          - type: mos
            name: Single-Listener Blind Native Check (n=1, 12 prompts, 1-5)
            value: 4.92
          - type: wer
            name: Round-Trip ASR WER (MMS-1B, ex-p10)
            value: 28.38
          - type: cer
            name: Round-Trip ASR CER (MMS-1B, ex-p10)
            value: 6.36
          - type: cer
            name: Round-Trip ASR CER (MMS-1B, raw ref ex-p10)
            value: 4.72
---

# Qwen3-TTS-1.7B Kikuyu (`kihahu/qwen3-tts-1.7b-kikuyu`)

**24 kHz zero-shot voice-cloning Text-to-Speech for Kikuyu (Gĩkũyũ)**, fine-tuned from [`Qwen/Qwen3-TTS-12Hz-1.7B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) on **72.8 hours (48,780 utterances across 322 speakers)** of Kikuyu speech.

- **Author:** Samuel Kihahu ([@kihahu](https://github.com/kihahu))
- **Preprint (Zenodo):** [zenodo.org/records/25572146](https://zenodo.org/records/25572146)
- **Code & Logged Benchmarks:** [github.com/kihahu/kikuyu-tts](https://github.com/kihahu/kikuyu-tts)
- **Model License:** `Apache-2.0` (trained on `CC-BY-4.0` Kikuyu speech; commercially usable with attribution — see [Licensing & Attribution](#licensing--attribution))
- **Companion Translator:** [`kihahu/qwen3-4b-en-kik-mt`](https://huggingface.co/kihahu/qwen3-4b-en-kik-mt) (English → Kikuyu LoRA MT, `20.18` BLEU / `2.86×` Meta NLLB on 4,299 pairs, `38.67` chrF on AfroBench FLORES-200)

---

## Audio Samples (Listen Directly)

### 1. Number Pronunciation Showcase (`2026`)
> **Input text:** *"Mwaka wa 2026 nĩ watũheire mawĩra maingĩ na kĩĩko kĩa kũrutana."*
> **Normalized (`kikuyu_numbers.py`):** *"Mwaka wa ngiri igĩrĩ na mĩrongo ĩĩrĩ na ithathatũ nĩ watũheire mawĩra maingĩ na kĩĩko kĩa kũrutana."*

| Model / Voice | Audio Sample | Notes |
| :--- | :--- | :--- |
| **`facebook/mms-tts-kik`** *(Meta baseline)* | <audio controls src="https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p10_meta_mms_base.wav"></audio> | Fails to pronounce `2026` (`1/5` MOS) |
| **Ours — Flagship Male (`Qwen3-TTS-1.7B` + `kikuyu_numbers.py`)** | <audio controls src="https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p10_qwen3_tts_kikuyu_male1_numbers.wav"></audio> | Natural deep Kikuyu voice, full Kikuyu numeral pronunciation |
| **Ours — Studio Female (`Qwen3-TTS-1.7B` + `kikuyu_numbers.py`)** | <audio controls src="https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p10_qwen3_tts_kikuyu_female1_numbers.wav"></audio> | Crisp studio clarity (`5/5` MOS) |

### 2. Conversational & Storytelling Samples

| Sample | Text | Audio |
| :--- | :--- | :--- |
| **Storytelling (Flagship Male — *Ngũrũ na Mbũkũ*)** | *"Tene mũno mũtitũ-inĩ mũhoreri na mũruru, nĩ gwatũũraga mbũkũ ĩmwe yarĩ na ihenya mũno..."* | <audio controls src="https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/nguru_na_mbuku_opening_male1.wav"></audio> |
| **Conversational (`p08`, Studio Female)** | *"Maitũ nĩarugire irio cia igũrũ rĩa meza na ciana igĩkena mũno."* | <audio controls src="https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu/resolve/main/samples/p08_qwen3_tts_kikuyu_conversational.wav"></audio> |

*(Demo audio clips were synthesized using cleaned studio reference prompts from `google/WaxalNLP` (`CC-BY-SA-4.0`); the model weights themselves are `Apache-2.0`.)*

---

## Highlights & Benchmark vs. Meta `facebook/mms-tts-kik`

Evaluated on a 12-prompt Kikuyu evaluation suite (conversational, literary/biblical, questions, numerals, and proper nouns) using independent round-trip Kikuyu ASR (`facebook/mms-1b-all`, `target_lang="kik"`) and an initial blind single-evaluator native-speaker listening check (`n=1` native Kikuyu speaker, 12 prompts, 1–5 scale, without a hidden human anchor; a larger multi-rater ITU-T P.800 study remains future work), plus an expanded `N=200` unseen-speaker benchmark (`51` speakers).

| Model | Architecture | Sample Rate | License | Native Check (`n=1`, 12p) ↑ | `ex-p10` WER ↓ | `ex-p10` CER ↓ | EOS % ↑ | Mean Dur | Pace (Ch/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`facebook/mms-tts-kik`** *(Meta official baseline)* | VITS (36M) | 16 kHz | `CC-BY-NC-4.0` | `3.08 / 5` | `37.47%` | `6.35%` | `100%` | `4.23s` | `12.1` |
| **Ours (`checkpoint-step-1000`, raw studio ref)** | **Qwen3-TTS 1.7B** | **24 kHz** | **`Apache-2.0`** | `4.00 / 5` | `30.32%` | **`4.72%`** | **`100%`** | `6.18s` | `8.2` |
| **Ours (`checkpoint-step-1000`, clean ref + numnorm + click-strip)** | **Qwen3-TTS 1.7B** | **24 kHz** | **`Apache-2.0`** | **`4.92 / 5`** | **`28.38%`** | `6.36%` | **`100%`** | **`3.85s`** | **`13.7`** |

#### Expanded Held-Out Unseen-Speaker Benchmark (`N = 200`, 51 Unseen Speakers, `x_vector_only`)

| Model | Overall WER ↓ (95% CI) | Overall CER ↓ (95% CI) | EOS % ↑ | Speaker Cosine ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` *(zero-shot)* | `86.82%` `[84.3, 89.2]` | `28.52%` `[27.5, 29.5]` | `100.0%` | `0.980` |
| `facebook/mms-tts-kik` *(Meta 1-spk VITS)* | `40.62%` `[38.2, 43.0]` | `8.23%` `[7.5, 8.9]` | `100.0%` | `0.930` |
| **Ours (`v1`, `checkpoint-step-1000`, `x_vector_only`)** | **`41.05%`** `[38.2, 44.0]` | **`8.60%`** `[7.7, 9.6]` | **`100.0%`** | **`0.980`** |

> **Why `ex-p10`?** Prompt `p10` contains the year `2026`. Our deterministic Kikuyu number normalizer (`scripts/kikuyu_numbers.py`) converts `2026` into natural spoken Kikuyu (*"ngiri igĩrĩ na mĩrongo ĩĩrĩ na ithathatũ"*), lifting the native rating on `p10` from **`1/5` on Meta MMS → `5/5`** on our model, while raw ASR compares spoken words against literal ASCII digits `"2026"`. `ex-p10` reports pure pronunciation accuracy across the other 11 prompts.

### Key Gains Over `facebook/mms-tts-kik`
- **+1.84 in blind single-listener native check** (`3.08 → 4.92 / 5.00` — eleven `5`s and one `4` across 12 test sentences; `n=1`, no hidden human anchor).
- **-24.3% relative Word Error Rate** (`37.47% → 28.38%` round-trip MMS-1B ASR WER).
- **Zero-shot voice cloning** from any 3–10 second reference clip (male or female, studio or narration) at **24 kHz**.
- **Commercial-friendly `Apache-2.0` weights** (replacing 16 kHz non-commercial `CC-BY-NC-4.0` VITS).

---

## Training Details & Engineering Fixes

### Data
- **Speech corpus:** **72.8 unique trimmed hours** (`48,780` train / `542` val utterances across **322 speakers**) from [`karanjaxyz/kikuyu-tts-filtered`](https://huggingface.co/datasets/karanjaxyz/kikuyu-tts-filtered) (derived from the African Next Voices Kenyan dataset `MCAA1-MSU/anv_data_ke` / `Anv-ke/kikuyu`, `CC-BY-4.0`).
- **Audio codec:** Pre-encoded into 12 Hz 16-codebook discrete tokens via `Qwen3-TTS-Tokenizer-12Hz`.
- **Training setup:** NVIDIA CUDA GPU, BF16 SDPA, AdamW, 2 epochs (`3,050` steps). Selected **`checkpoint-step-1000`** with `x_vector_only_mode=True`, confirmed via native-speaker A/B listening tests (vs. `step-1500`, `step-2500`, and short-clip ICL) as the optimal balance of native Kikuyu prosody and clean studio voice fidelity.
- **Inference requirements:** NVIDIA CUDA GPU with ~6–8 GB VRAM (BF16).

### 4 Consolidated Upstream `Qwen3-TTS` SFT Fixes Applied
To make upstream `QwenLM/Qwen3-TTS` supervised fine-tuning viable outside its pretrained languages, we consolidated and applied fixes for four alignment bugs previously tracked in community issues (`#371`, `#406`) and PRs (`#188`, `#278`, `#399`, still unmerged in upstream `main`), and empirically quantified their impact:
1. **Missing `talker.text_projection(...)`** on text embeddings before summing with codec embeddings.
2. **Double-shifted Causal LM labels** (`codec_0_labels[:, 1:]` passed into `ForCausalLMLoss`, which already shifts internally).
3. **Off-by-one `past_hidden` alignment** passed into the sub-talker (`codec_mask[:, :-1]` instead of `hidden_states[:, :-1, :][codec_mask[:, 1:]]`).
4. **Double-shifted sub-talker loss** inside `code_predictor.forward_finetune()`, replaced with unshifted cross-entropy over `talker_codec_ids[:, 1:]`.

Applying all four fixes dropped Step-0 loss from **`14.31 → 3.72`**, turned unintelligible output (`CER > 200%`, `66.7%` EOS) into **`4.7–6.4%` CER** with **`100%` EOS**, and preserved clean zero-shot voice cloning.

### Production Inference Best Practices
1. **Normalize numbers before synthesis:** Pass text through [`scripts/kikuyu_numbers.py`](https://github.com/kihahu/kikuyu-tts/blob/main/scripts/kikuyu_numbers.py) so digits (`2026`, `31,915`) are pronounced in fluent Kikuyu.
2. **Recommended v1 flagship voice (`x_vector_only_mode=True`):** Use a clean, chime-free 3–10s 24 kHz mono studio reference clip (for v1 storytelling/narration, our cleanest tested reference is a deep male studio voice trimmed from `google/WaxalNLP` `Male_1`; additional studio multi-voice presets are planned for v2). Optional `strip_isolated_edge_clicks()` in `scripts/eval_qwen3_checkpoint.py` guarantees pop-free boundaries.
3. **Long-form audiobooks:** Chunk passages on sentence boundaries (`<= 155` chars), apply uniform RMS leveling (`~0.125 RMS`), and use a lightweight pace/EOS retry guard (`10.5–20.0 chars/sec`) so multi-minute stories stay crisp and consistent.

---

## Quickstart Usage

```bash
pip install qwen-tts soundfile torch
```

```python
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    "kihahu/qwen3-tts-1.7b-kikuyu",
    dtype=torch.bfloat16,
    attn_implementation="sdpa",
    device_map="cuda:0",
)

# Provide any clean 3-10s Kikuyu (or multilingual) studio reference voice clip
voice_prompt = model.create_voice_clone_prompt(
    ref_audio="path/to/clean_reference_voice.wav",
    x_vector_only_mode=True,
)

text = "Mũthenya ũmwe mũthamaki aarĩ na ũhoro wa kũhe andũ ake."
wavs, sr = model.generate_voice_clone(
    text=text,
    language="Auto",
    voice_clone_prompt=voice_prompt,
    non_streaming_mode=True,
    max_new_tokens=300,
    temperature=0.7,
    top_p=0.85,
    repetition_penalty=1.05,
)

sf.write("kikuyu_sample.wav", wavs[0], sr)
```

---

## Licensing & Attribution

- **Model weights:** Released under **`Apache-2.0`** (matching `Qwen/Qwen3-TTS-12Hz-1.7B-Base`). See the `NOTICE` file for attribution requirements.
- **Training speech attribution:** Fine-tuned on Kikuyu speech derived from African Next Voices (`MCAA1-MSU/anv_data_ke` / `karanjaxyz/kikuyu-tts-filtered`, **`CC-BY-4.0`**).
- **Optional evaluation/demo reference voices:** Our studio evaluation references were trimmed from [`google/WaxalNLP`](https://huggingface.co/datasets/google/WaxalNLP) (`kik_tts`, **`CC-BY-SA-4.0`**). They are **not** baked into the model weights and are kept separate; for commercial products without ShareAlike obligations, pair this model with your own recorded or commercially licensed 5-second reference voice clip.

---

## Limitations & Responsible Use

- Designed for **Kikuyu (Gĩkũyũ)** text with proper orthography (`ĩ`, `ũ`). Stripped-diacritic text may reduce vowel accuracy.
- Do not use zero-shot voice cloning to impersonate individuals without explicit consent.

---

## Citation

If you use this model, training fixes, or benchmark in your research or products, please cite:

```bibtex
@misc{kihahu2026qwen3ttskikuyu,
  author       = {Kihahu, Samuel},
  title        = {Qwen3-TTS-1.7B Kikuyu: 24 kHz Zero-Shot Voice-Cloning Text-to-Speech for Gĩkũyũ},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/kihahu/qwen3-tts-1.7b-kikuyu}},
  note         = {Code and recipes: \url{https://github.com/kihahu/kikuyu-tts}}
}
```
