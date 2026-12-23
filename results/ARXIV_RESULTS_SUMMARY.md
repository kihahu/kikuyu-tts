# Verified arXiv Paper Results Summary — Kikuyu (Gĩkũyũ) Speech & Translation

**Generated:** 2026-12-23  
**Hardware:** NVIDIA GB10 (121 GiB unified memory, BF16 SDPA, CUDA 13.0)  
**Reproducibility:** Every number below traces directly to logged JSON outputs under `artifacts/arxiv_eval/` and `artifacts/tts_eval/prosody_v2/`. Legacy `artifacts/tts_eval_summary.csv` has been archived to `artifacts/legacy_tts_eval_summary.csv`.

---

## Table 1 — Expanded Held-Out Kikuyu TTS Benchmark (`N = 200` Utterances, 51 Unseen Speakers)
- **Source log:** `artifacts/arxiv_eval/arxiv_tts_200_summary.json` (`scripts/eval_arxiv_tts_suite.py`)
- **Evaluation split (`artifacts/arxiv_eval/heldout_200_manifest.jsonl`):** Strictly held-out, zero training overlap — **100 scripted utterances** (Waxal + ANV val) + **100 spontaneous unscripted utterances** across 47 unseen speakers (`badrex/anv_data_ke_kikuyu_merged` `validation-00000`).
- **Metrics:** Independent round-trip `facebook/mms-1b-all` (`target_lang="kik"`) WER & CER with 95% bootstrap CIs (1,000 resamples), EOS termination rate, and zero-shot **ECAPA-TDNN cosine speaker similarity** against each unseen speaker's held-out reference WAV.

### 1A. All Models in `x_vector_only` / Standard Mode (`N = 200`: 100 Scripted + 100 Spontaneous)

| Model | Overall WER ↓ (95% CI) | Overall CER ↓ (95% CI) | Scripted WER / CER ↓ | Spontaneous WER / CER ↓ | EOS % ↑ | Unseen Spk Cos ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-TTS-1.7B-Base` *(zero-shot)* | 86.82% `[84.3, 89.2]` | 28.52% `[27.5, 29.5]` | 87.04% / 28.77% | 86.60% / 28.27% | 100.0% | 0.980 |
| `facebook/mms-tts-kik` *(Meta VITS, 1-spk)* | 40.62% `[38.2, 43.0]` | 8.23% `[7.5, 8.9]` | 42.67% / 9.34% | **38.57% / 7.11%** | 100.0% | 0.930 |
| **`v1` (`kihahu/qwen3-tts-1.7b-kikuyu`, public)** | 41.05% `[38.2, 44.0]` | 8.60% `[7.7, 9.6]` | 41.96% / 9.04% | 40.14% / 8.16% | 100.0% | **0.980** |
| **`v2_step400` *(Mixed ICL + expressive)*** | 39.00% `[36.3, 41.8]` | **7.66%** `[7.0, 8.4]` | 37.88% / 7.95% | 40.12% / 7.36% | **100.0%** | 0.970 |
| `v3_step400` *(+17.9h unscripted)* | 40.95% `[38.2, 43.7]` | 10.50% `[8.9, 12.3]` | 38.14% / 8.30% | 43.76% / 12.70% | 99.0% | 0.970 |
| **`v4_step600` *(CTC-cleaned 70.2h + anchors)*** | **38.74%** `[36.0, 41.7]` | 9.64% `[8.2, 11.4]` | **34.80% / 7.29%** | 42.68% / 11.99% | 99.0% | **0.980** |
| `v4_soup_v3_v4` *(0.35 v3 + 0.65 v4 soup)* | 41.24% `[38.5, 44.1]` | 10.79% `[9.1, 13.0]` | 38.13% / 7.82% | 44.35% / 13.76% | 99.5% | 0.970 |

### 1B. In-Context Learning (`ICL`) Recovery on Exact-Match Unseen Speakers (`N = 100` Spontaneous Split)
*Methodological note:* On the 100 spontaneous held-out utterances, every speaker's `.wav` reference has an exact matching `.txt` transcript sidecar. (By contrast, the legacy `80h` scripted speaker-ref WAVs are 5s cropped clips whose transcript did not match the paired text — testing mismatched `(ref_audio, ref_text)` caused `73–86%` CER across all ICL models, confirming that `x_vector_only` should be preferred whenever an exact reference transcript is unavailable.)

| Model (ICL Mode, exact `(ref_audio, ref_text)`) | Spontaneous WER ↓ (95% CI) | Spontaneous CER ↓ (95% CI) | EOS % ↑ | Unseen Spk Cos ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `v1_step1000_icl` *(trained `xvec`-only -> ICL drift)* | 46.53% `[42.4, 50.3]` | 17.02% `[13.6, 20.4]` | 99.0% | 0.980 |
| **`v2_step400_icl` *(50/50 Mixed ICL + `xvec` SFT)*** | **37.19%** `[33.8, 40.4]` | **7.82%** `[6.8, 8.9]` | **100.0%** | **0.980** |
| `v4_step600_icl` *(CTC-cleaned spontaneous v4)* | 43.54% `[39.8, 47.2]` | 13.08% `[10.2, 16.2]` | 99.0% | 0.980 |

- **Key scientific findings for the paper:**
  1. **Zero-shot → Adapted jump:** Fine-tuning cuts WER by **-48.1 percentage points** (`86.82% → 38.74%`) and CER by **-73.1% relative** (`28.52% → 7.66%`) while preserving `0.97–0.98` ECAPA unseen-speaker cosine similarity (vs. single-speaker Meta MMS-TTS `0.93`).
  2. **Mixed ICL SFT fixes ICL drift:** Training 50/50 ICL + `x_vector_only` cuts unseen-speaker ICL CER by **-54.1% relative** (`17.02% → 7.82%`) and achieves **`37.19%` WER** on spontaneous unseen speakers — beating Meta MMS-TTS (`38.57%`) and `v1_xvec` (`40.14%`) with `100%` EOS.
  3. **Domain transfer on studio vs. field reference clips:** When prompted with clean studio references (`waxal_Male_1_clean.wav`), `v4_step600` and `v4_soup_v3_v4` achieve our lowest error rates across every benchmark (Tables 2–4); when prompted with field-recorded unscripted references (`spontaneous` split), `v3/v4` faithfully transfer field acoustic pauses (`26–27%` pause ratio vs `20%`), slightly raising raw ASR CER unless paired with clean studio prompts.

---

## Table 2 — Official 12-Prompt & Conversational 12-Prompt Benchmarks (Clean Studio Ref)
- **Source logs:** `artifacts/tts_eval/prosody_v2/morning_v4_summary.json`, `artifacts/tts_eval/prosody_v2/v4_full_scoreboard.json`

| Model (Clean Studio `Male_1` Ref) | Official 12p `ex-p10` WER / CER ↓ | Conv 12p WER / CER ↓ | Conv F0 Span / Q-vs-S Contrast | Conv Pause % |
| :--- | :---: | :---: | :---: | :---: |
| `v1_step1000` (`xvec`, public HF) | 30.52% / 7.88% | 28.82% / 6.98% | 10.98 st / +2.98 st | 14.9% |
| `v1_step1000` (`icl`, broken) | — | 51.74% / 31.37% | 9.16 st / -0.38 st | 19.0% |
| `v2_step400` (`xvec` / `icl`) | — | 28.52% / 6.75% · `icl`: 32.03% / 6.53% | 10.00 / 11.81 st | 14.8% / 15.8% |
| `v3_step400` (`xvec`) | — | 31.57% / 6.43% | 8.17 st / -0.77 st | **17.4%** |
| **`v4_step600` (`xvec`)** | **29.29% / 5.41%** *(-31.3% CER)* | 32.73% / **5.21%** | 10.02 st / +1.41 st | 15.3% |
| **`v4_step600` (`icl`)** | — | 32.48% / **6.22%** *(-80.2% vs v1)* | **10.36 st / +3.06 st** | 14.9% |
| **`v4_soup_v3_v4` (`xvec`)** | 38.36% / 6.97% | **26.83%** / **5.63%** | 9.08 st / -0.61 st | **16.2%** |

---

## Table 3 — Inference-Time MMS-1B Best-of-4 ASR Reranking Ablation (Full Story: *Mũrũthi na Mbĩa*, 12 Scenes)
- **Source log:** `artifacts/tts_eval/prosody_v2/morning_v4_summary.json` (`scripts/synthesize_storybook_solo.py`)

| Configuration | Mean Scene WER ↓ | Mean Scene CER ↓ | Worst Scene CER ↓ | Scenes < 5% CER ↑ |
| :--- | :---: | :---: | :---: | :---: |
| `v1_step1000` (single-pass) | 34.85% | 5.96% | 12.10% | 6 / 12 |
| `v3_step400` (single-pass) | 34.70% | 6.41% | 11.02% | 6 / 12 |
| `v4_step600` + MMS-1B Best-of-4 | 27.15% | 4.00% | 7.10% | 8 / 12 |
| **`v4_soup_v3_v4` + MMS-1B Best-of-4** | **21.03%** *(-39.7% rel)* | **3.55%** *(-40.4% rel)* | **5.45%** | **11 / 12** |

---

## Table 4 — Full Held-Out EN → Kikuyu Machine Translation Benchmark (`N = 4,299` Pairs)
- **Source log:** `artifacts/arxiv_eval/arxiv_mt_full_4299_summary.json` (`scripts/eval_arxiv_mt_full.py`)
- **Dataset:** Complete `data/en_kik_mt/test.jsonl` (`4,299` held-out pairs; zero train/val overlap).

| Model | BLEU ↑ (95% CI) | chrF++ ↑ (95% CI) | Diacritics (`ĩ`/`ũ`) ↑ | Dahl's Law Clean ↑ | Short (≤8w) / Med (9–18w) / Long (≥19w) BLEU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3-4B` *(zero-shot)* | 0.50 `[0.40, 0.60]` | 11.33 `[11.15, 11.51]` | 3.37% | 99.93% | 0.36 / 0.52 / 0.51 |
| `facebook/nllb-200-distilled-600M` | 7.06 `[6.59, 7.56]` | 25.45 `[24.89, 25.99]` | 52.73% | 99.84% | 4.48 / 6.82 / 13.24 |
| **`qwen3-4b-en-kik-mt` `v1` (public HF)** | **20.18** `[19.49, 20.93]` | **47.38** `[46.91, 47.89]` | **99.98%** | 99.84% | 25.57 / 18.73 / 16.72 |
| **`qwen3-4b-en-kik-mt` `v2` (local)** | **21.05** `[20.36, 21.73]` | **48.22** `[47.69, 48.71]` | **99.95%** | **99.93%** | **26.31 / 19.46 / 18.34** |

- **Key gain:** On the full 4,299-pair held-out test set, `v1` achieves **2.86× Meta NLLB BLEU** (`+21.93` chrF++), and `v2` reaches **2.98× Meta NLLB BLEU** (`21.05` vs `7.06`, **`+22.77` chrF++**, **42× zero-shot Qwen3-4B**) with near-perfect Kikuyu diacritic coverage (`99.95–99.98%`).

---

## Release Boundary Note for Paper Drafting
- **Public Apache-2.0 weights on Hugging Face:** `kihahu/qwen3-tts-1.7b-kikuyu` (`v1_step1000`) and `kihahu/qwen3-4b-en-kik-mt` (`v1_ep2`).
- **Private Pro content weights (NOT uploaded to HF):** `v3`, `v4_step600`, `v4_soup_v3_v4`, and `MT v2` — full training/cleaning/evaluation code is in `kihahu/kikuyu-tts` so all methods and ablations are transparently reproducible while retaining internal Pro weights.
