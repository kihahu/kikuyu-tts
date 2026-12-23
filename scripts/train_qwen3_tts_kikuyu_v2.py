#!/usr/bin/env python3
"""Mixed ICL + x-vector BF16 SFT (v2) for Qwen3-TTS-12Hz-1.7B-Base on Kikuyu.

Upgrades over v1 (`train_qwen3_tts_kikuyu.py`):
  - Trains BOTH `x_vector_only` AND In-Context Learning (`icl_mode=True`) prompts in the exact
    `generate_icl_prompt(non_streaming_mode=True)` embedding layout of `modeling_qwen3_tts.py`,
    pairing two utterances from the same speaker so the talker learns live Kikuyu prosody,
    phrasing, and tonal contours from reference audio codes (not just speaker timbre).
  - Masks Causal LM & sub-talker loss strictly to the target utterance (never supervising the
    reference prompt frames), while summing all 16 codebooks on BOTH reference and target frames.
  - Supports multi-source mixing & upweighting (e.g. combining the 72.8h ANV/Waxal base JSONL
    with upweighted pure-Kikuyu conversational turns from `prepare_conversational_kikuyu.py`).
  - Supports continuing directly from `checkpoint-step-1000` (recommended with lower LR `1e-5`)
    and logs BOTH `x_vector_only` and `ICL` Kikuyu eval audio samples to TensorBoard.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoConfig, get_cosine_schedule_with_warmup

from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel


def extract_ref_mel(wav_path: str, target_sr: int = 24000) -> torch.Tensor:
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=target_sr)
    mel = mel_spectrogram(
        torch.from_numpy(wav).unsqueeze(0),
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    ).transpose(1, 2)
    return mel


def load_jsonl_rows(path: str, repeat: int = 1) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if repeat <= 1:
        return rows
    out: list[dict[str, Any]] = []
    for _ in range(repeat):
        out.extend(rows)
    return out


class KikuyuMixedICLQwenTTSDataset(Dataset):
    """Dataset supporting mixed `x_vector_only` and `ICL` (same-speaker prompt pairing)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        processor: Any,
        config: Any,
        spk_embs: dict[str, torch.Tensor],
        *,
        icl_prob: float = 0.5,
        max_ref_frames: int = 150,  # ~12s at 12.5Hz
        max_total_frames: int = 480,  # ~38s total codec frames
        seed: int = 42,
    ) -> None:
        self.rows = rows
        self.processor = processor
        self.config = config
        self.spk_embs = spk_embs
        self.icl_prob = float(icl_prob)
        self.max_ref_frames = int(max_ref_frames)
        self.max_total_frames = int(max_total_frames)
        self.rng = random.Random(seed)

        # Index utterances per speaker_id for same-speaker ICL reference pairing
        self.by_speaker: dict[str, list[int]] = collections.defaultdict(list)
        for idx, r in enumerate(rows):
            spk = r.get("speaker_id") or r.get("ref_audio") or "unknown"
            # Eligible as ICL prompt if concise (<= max_ref_frames) and non-empty text
            n_frames = len(r.get("audio_codes") or [])
            if 18 <= n_frames <= self.max_ref_frames and (r.get("text") or "").strip():
                self.by_speaker[spk].append(idx)

    def __len__(self) -> int:
        return len(self.rows)

    def _tokenize_assistant_text(self, text: str) -> torch.Tensor:
        formatted = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ids = self.processor(text=formatted, return_tensors="pt", padding=True)["input_ids"]
        return ids.unsqueeze(0) if ids.dim() == 1 else ids

    def _tokenize_ref_text(self, text: str) -> torch.Tensor:
        formatted = f"<|im_start|>assistant\n{text}<|im_end|>\n"
        ids = self.processor(text=formatted, return_tensors="pt", padding=True)["input_ids"]
        return ids.unsqueeze(0) if ids.dim() == 1 else ids

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.rows[idx]
        tgt_full = self._tokenize_assistant_text(item["text"])
        role_ids = tgt_full[0, :3]         # <|im_start|>assistant\n
        tgt_text_ids = tgt_full[0, 3:-5]   # target text tokens only
        tgt_codes = torch.tensor(item["audio_codes"], dtype=torch.long)
        spk_emb = self.spk_embs[item["ref_audio"]]

        ref_text_ids = None
        ref_codes = None

        if self.icl_prob > 0.0 and self.rng.random() < self.icl_prob:
            spk = item.get("speaker_id") or item.get("ref_audio") or "unknown"
            candidates = self.by_speaker.get(spk) or []
            if candidates:
                # Pick a different utterance from the same speaker as ICL prosody prompt
                for _ in range(6):
                    c_idx = self.rng.choice(candidates)
                    if c_idx != idx and self.rows[c_idx]["text"] != item["text"]:
                        cand = self.rows[c_idx]
                        c_codes = torch.tensor(cand["audio_codes"], dtype=torch.long)
                        if c_codes.shape[0] + tgt_codes.shape[0] <= self.max_total_frames:
                            ref_full = self._tokenize_ref_text(cand["text"])
                            ref_text_ids = ref_full[0, 3:-2]
                            ref_codes = c_codes
                            break

        return {
            "role_ids": role_ids,
            "tgt_text_ids": tgt_text_ids,
            "tgt_codes": tgt_codes,
            "ref_text_ids": ref_text_ids,
            "ref_codes": ref_codes,
            "spk_emb": spk_emb,
        }

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        seq_lens = []
        for b in batch:
            l_txt = b["tgt_text_ids"].shape[0] + (b["ref_text_ids"].shape[0] if b["ref_text_ids"] is not None else 0)
            c_ref = b["ref_codes"].shape[0] if b["ref_codes"] is not None else 0
            c_tgt = b["tgt_codes"].shape[0]
            # 8 prefix + L_txt + 1 (tts_eos) + 1 (codec_bos) + c_ref + c_tgt + 1 (codec_eos)
            seq_lens.append(11 + l_txt + c_ref + c_tgt)

        bsz = len(batch)
        max_len = max(seq_lens)

        input_ids = torch.zeros((bsz, max_len, 2), dtype=torch.long)
        codec_ids = torch.zeros((bsz, max_len, 16), dtype=torch.long)
        text_embedding_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        # `codec_sub_embed_mask`: True on BOTH ref_codes and tgt_codes (sum codebooks 1..15 into inputs)
        codec_sub_embed_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        # `codec_loss_mask`: True ONLY on tgt_codes (supervise sub-talker on target frames only)
        codec_loss_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        codec_0_labels = torch.full((bsz, max_len), -100, dtype=torch.long)

        tc = self.config.talker_config
        prefix_codec = torch.tensor(
            [
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
                0,  # slot 6 replaced by speaker_embedding
                tc.codec_pad_id,
            ],
            dtype=torch.long,
        )

        for i, b in enumerate(batch):
            role_ids = b["role_ids"]
            tgt_text_ids = b["tgt_text_ids"]
            tgt_codes = b["tgt_codes"]
            ref_text_ids = b["ref_text_ids"]
            ref_codes = b["ref_codes"]

            if ref_text_ids is not None and ref_codes is not None:
                content_text = torch.cat([ref_text_ids, tgt_text_ids], dim=0)
                c_ref = ref_codes.shape[0]
            else:
                content_text = tgt_text_ids
                c_ref = 0

            l_txt = content_text.shape[0]
            c_tgt = tgt_codes.shape[0]
            c_start = 8 + l_txt + 2
            t_start = c_start + c_ref
            eos_pos = t_start + c_tgt
            seq_i = eos_pos + 1

            # --- Text channel (matches modeling_qwen3_tts.py non_streaming_mode=True) ---
            input_ids[i, 0:3, 0] = role_ids
            input_ids[i, 3:7, 0] = self.config.tts_pad_token_id
            input_ids[i, 7, 0] = self.config.tts_bos_token_id
            input_ids[i, 8 : 8 + l_txt, 0] = content_text
            input_ids[i, 8 + l_txt, 0] = self.config.tts_eos_token_id
            input_ids[i, 8 + l_txt + 1 : seq_i, 0] = self.config.tts_pad_token_id
            text_embedding_mask[i, :seq_i] = True

            # --- Codec channel ---
            input_ids[i, 3:8, 1] = prefix_codec
            input_ids[i, 8 : 8 + l_txt + 1, 1] = tc.codec_pad_id
            input_ids[i, 8 + l_txt + 1, 1] = tc.codec_bos_id

            if c_ref > 0 and ref_codes is not None:
                input_ids[i, c_start:t_start, 1] = ref_codes[:, 0]
                codec_ids[i, c_start:t_start, :] = ref_codes
                codec_sub_embed_mask[i, c_start:t_start] = True

            input_ids[i, t_start:eos_pos, 1] = tgt_codes[:, 0]
            input_ids[i, eos_pos, 1] = tc.codec_eos_token_id
            codec_ids[i, t_start:eos_pos, :] = tgt_codes
            codec_sub_embed_mask[i, t_start:eos_pos] = True

            # Supervise ONLY target audio frames + codec_eos
            codec_0_labels[i, t_start:eos_pos] = tgt_codes[:, 0]
            codec_0_labels[i, eos_pos] = tc.codec_eos_token_id
            codec_loss_mask[i, t_start:eos_pos] = True

            codec_embedding_mask[i, 3:seq_i] = True
            codec_embedding_mask[i, 6] = False  # slot 6 gets ECAPA speaker_embedding
            attention_mask[i, :seq_i] = 1

        spk_embs = torch.stack([b["spk_emb"] for b in batch], dim=0)
        return {
            "input_ids": input_ids,
            "spk_embs": spk_embs,
            "attention_mask": attention_mask,
            "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
            "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
            "codec_0_labels": codec_0_labels,
            "codec_ids": codec_ids,
            "codec_sub_embed_mask": codec_sub_embed_mask,
            "codec_loss_mask": codec_loss_mask,
        }


def build_talker_input_embeddings(model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    """Build talker input embeddings identically to Qwen3TTS.generate(non_streaming_mode=True)."""
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    codec_ids = batch["codec_ids"].to(device, non_blocking=True)
    spk_embs = batch["spk_embs"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    text_embedding_mask = batch["text_embedding_mask"].to(device, non_blocking=True)
    codec_embedding_mask = batch["codec_embedding_mask"].to(device, non_blocking=True)
    codec_sub_embed_mask = batch["codec_sub_embed_mask"].to(device, non_blocking=True)

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    input_text_embedding = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids)) * text_embedding_mask
    input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = spk_embs

    input_embeddings = input_text_embedding + input_codec_embedding
    sub_mask_unsq = codec_sub_embed_mask.unsqueeze(-1)
    for i in range(1, 16):
        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        input_embeddings = input_embeddings + (codec_i_embedding * sub_mask_unsq)
    return input_embeddings


def compute_batch_loss(
    model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_embeddings = build_talker_input_embeddings(model, batch, device)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    codec_0_labels = batch["codec_0_labels"].to(device, non_blocking=True)
    codec_ids = batch["codec_ids"].to(device, non_blocking=True)
    codec_loss_mask = batch["codec_loss_mask"].to(device, non_blocking=True)

    outputs = model.talker(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        labels=codec_0_labels,
        output_hidden_states=True,
    )

    hidden_states = outputs.hidden_states[0][-1]
    talker_hidden_states = hidden_states[:, :-1, :][codec_loss_mask[:, 1:]]
    talker_codec_ids = codec_ids[codec_loss_mask]

    sub_talker_logits, _ = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)
    sub_talker_loss = F.cross_entropy(
        sub_talker_logits.reshape(-1, sub_talker_logits.size(-1)).float(),
        talker_codec_ids[:, 1:].reshape(-1),
    )
    talker_loss = outputs.loss
    total_loss = talker_loss + 0.3 * sub_talker_loss
    return total_loss, talker_loss, sub_talker_loss


@torch.no_grad()
def evaluate_val(model: torch.nn.Module, val_loader: DataLoader, device: torch.device, max_batches: int = 50) -> tuple[float, float, float]:
    model.eval()
    tot_l, tok_l, sub_l, n = 0.0, 0.0, 0.0, 0
    for idx, batch in enumerate(val_loader):
        if max_batches > 0 and idx >= max_batches:
            break
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, t_loss, s_loss = compute_batch_loss(model, batch, device)
        tot_l += loss.item()
        tok_l += t_loss.item()
        sub_l += s_loss.item()
        n += 1
    model.train()
    if n == 0:
        return 0.0, 0.0, 0.0
    return tot_l / n, tok_l / n, sub_l / n


@torch.no_grad()
def log_eval_audio(
    qwen3tts: Qwen3TTSModel,
    writer: SummaryWriter,
    step: int,
    eval_text: str,
    eval_ref_audio: str,
    eval_ref_text: str = "",
) -> None:
    if not eval_ref_audio or not Path(eval_ref_audio).is_file():
        return
    qwen3tts.model.eval()
    try:
        wavs, sr = qwen3tts.generate_voice_clone(
            text=eval_text,
            language="Auto",
            ref_audio=eval_ref_audio,
            x_vector_only_mode=True,
            non_streaming_mode=True,
            max_new_tokens=300,
        )
        if wavs and len(wavs[0]) > 0:
            writer.add_audio("eval/kikuyu_xvec", np.asarray(wavs[0], dtype=np.float32), step, sample_rate=sr)

        if eval_ref_text.strip():
            wavs_icl, sr_icl = qwen3tts.generate_voice_clone(
                text=eval_text,
                language="Auto",
                ref_audio=eval_ref_audio,
                ref_text=eval_ref_text.strip(),
                x_vector_only_mode=False,
                non_streaming_mode=True,
                max_new_tokens=300,
            )
            if wavs_icl and len(wavs_icl[0]) > 0:
                writer.add_audio("eval/kikuyu_icl", np.asarray(wavs_icl[0], dtype=np.float32), step, sample_rate=sr_icl)
    except Exception as exc:
        print(f"[warn] eval audio synthesis failed at step {step}: {exc}", flush=True)
    finally:
        qwen3tts.model.train()


def save_base_checkpoint(init_model_path: str, model: torch.nn.Module, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(init_model_path)
    for item in src.iterdir():
        if item.name == "model.safetensors":
            continue
        dst = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(out_dir / "model.safetensors"))
    print(f"Saved v2 base voice-cloning checkpoint -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mixed ICL + x-vector BF16 SFT (v2) for Qwen3-TTS Kikuyu intonation.")
    parser.add_argument(
        "--init-model-path",
        default="artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_80h_v1/checkpoint-step-1000",
        help="Start from v1 checkpoint-step-1000 (recommended) or models/Qwen3-TTS-12Hz-1.7B-Base-HF",
    )
    parser.add_argument("--base-train-jsonl", default="data/qwen3_tts_kikuyu_80h/train_with_codes.jsonl")
    parser.add_argument("--base-val-jsonl", default="data/qwen3_tts_kikuyu_80h/val_with_codes.jsonl")
    parser.add_argument("--conv-train-jsonl", default="", help="Pure-Kikuyu conversational JSONL from prepare_conversational_kikuyu.py")
    parser.add_argument("--conv-val-jsonl", default="", help="Conversational val JSONL")
    parser.add_argument("--conv-repeat", type=int, default=4, help="Upweight factor for conversational turns in train")
    parser.add_argument("--icl-prob", type=float, default=0.5, help="Fraction of training examples formatted as ICL prosody prompts")
    parser.add_argument("--max-ref-frames", type=int, default=150, help="Max 12.5Hz frames (~12s) for ICL reference utterance")
    parser.add_argument("--output-dir", default="artifacts/qwen3_tts_kikuyu_sft")
    parser.add_argument("--run-name", default="qwen3_1p7b_kik_conv_icl_v2")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5, help="Recommended 1e-5 when continuing from step-1000; 2e-5 from base")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard cap on optimizer steps (0 = full num-epochs)")
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=400)
    parser.add_argument("--max-val-batches", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-ref-audio", default="")
    parser.add_argument("--eval-ref-text", default="")
    parser.add_argument(
        "--eval-text",
        default="Wee nĩũgũka rĩu, kana nĩũgũcoka rũciinĩ? Nĩ wega mũno tũkĩarie ũhoro ũyũ wega!",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir).resolve() / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    if args.base_train_jsonl and Path(args.base_train_jsonl).is_file():
        base_r = load_jsonl_rows(args.base_train_jsonl, repeat=1)
        train_rows.extend(base_r)
        print(f"Loaded {len(base_r)} base train rows from {args.base_train_jsonl}", flush=True)
    if args.conv_train_jsonl and Path(args.conv_train_jsonl).is_file():
        conv_r = load_jsonl_rows(args.conv_train_jsonl, repeat=args.conv_repeat)
        train_rows.extend(conv_r)
        print(f"Loaded {len(conv_r)} conversational train rows (x{args.conv_repeat}) from {args.conv_train_jsonl}", flush=True)
    if not train_rows:
        raise SystemExit("No training rows loaded; check --base-train-jsonl / --conv-train-jsonl.")

    if args.conv_val_jsonl and Path(args.conv_val_jsonl).is_file():
        val_rows.extend(load_jsonl_rows(args.conv_val_jsonl, repeat=1))
    if args.base_val_jsonl and Path(args.base_val_jsonl).is_file():
        val_rows.extend(load_jsonl_rows(args.base_val_jsonl, repeat=1))
    print(f"Total train rows={len(train_rows)} | val rows={len(val_rows)} | icl_prob={args.icl_prob}", flush=True)

    print(f"Loading Qwen3TTSModel from {args.init_model_path} (bf16, sdpa)...", flush=True)
    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.init_model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=str(device),
    )
    config = AutoConfig.from_pretrained(args.init_model_path)
    model = qwen3tts.model

    if hasattr(model, "speaker_encoder") and model.speaker_encoder is not None:
        model.speaker_encoder.eval()
        for p in model.speaker_encoder.parameters():
            p.requires_grad = False

    unique_refs = sorted({r["ref_audio"] for r in train_rows} | {r["ref_audio"] for r in val_rows})
    if (not args.eval_ref_audio or not Path(args.eval_ref_audio).is_file()) and unique_refs:
        conv_refs = [r for r in unique_refs if "conv_" in Path(r).name]
        args.eval_ref_audio = conv_refs[0] if conv_refs else unique_refs[0]
        txt_sidecar = Path(args.eval_ref_audio).with_suffix(".txt")
        if not args.eval_ref_text and txt_sidecar.is_file():
            args.eval_ref_text = txt_sidecar.read_text(encoding="utf-8").strip()
        print(f"Auto-selected eval_ref_audio: {args.eval_ref_audio}", flush=True)

    print(f"Precomputing ECAPA speaker embeddings for {len(unique_refs)} unique speakers...", flush=True)
    spk_embs: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for ref_path in unique_refs:
            mel = extract_ref_mel(ref_path).to(device=device, dtype=torch.bfloat16)
            spk_embs[ref_path] = model.speaker_encoder(mel)[0].detach().cpu()

    train_ds = KikuyuMixedICLQwenTTSDataset(
        train_rows,
        qwen3tts.processor,
        config,
        spk_embs,
        icl_prob=args.icl_prob,
        max_ref_frames=args.max_ref_frames,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=train_ds.collate_fn,
        drop_last=True,
    )

    val_loader_xvec = None
    val_loader_icl = None
    if val_rows:
        val_ds_xvec = KikuyuMixedICLQwenTTSDataset(val_rows, qwen3tts.processor, config, spk_embs, icl_prob=0.0, seed=args.seed)
        val_loader_xvec = DataLoader(val_ds_xvec, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=val_ds_xvec.collate_fn)
        val_ds_icl = KikuyuMixedICLQwenTTSDataset(val_rows, qwen3tts.processor, config, spk_embs, icl_prob=1.0, seed=args.seed)
        val_loader_icl = DataLoader(val_ds_icl, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=val_ds_icl.collate_fn)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = args.max_steps if args.max_steps > 0 else (steps_per_epoch * args.num_epochs)
    warmup_steps = max(10, int(total_opt_steps * args.warmup_ratio))
    print(
        f"Plan: {args.num_epochs} epochs | eff_bs={args.batch_size * args.grad_accum} | "
        f"total_opt_steps={total_opt_steps} | warmup={warmup_steps} | lr={args.lr:.1e}",
        flush=True,
    )

    optimizer = AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    if val_loader_xvec is not None and val_loader_icl is not None:
        vx, _, _ = evaluate_val(model, val_loader_xvec, device, args.max_val_batches)
        vi, _, _ = evaluate_val(model, val_loader_icl, device, args.max_val_batches)
        print(f"[Step 0 baseline] val_xvec={vx:.4f} | val_icl={vi:.4f}", flush=True)
        writer.add_scalar("loss/val_xvec", vx, 0)
        writer.add_scalar("loss/val_icl", vi, 0)
    log_eval_audio(qwen3tts, writer, 0, args.eval_text, args.eval_ref_audio, args.eval_ref_text)

    model.train()
    global_step = 0
    best_val = float("inf")
    running_tot = running_tok = running_sub = 0.0
    running_n = 0
    t0 = time.time()

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.num_epochs):
        for micro_step, batch in enumerate(train_loader, 1):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, tok_loss, sub_loss = compute_batch_loss(model, batch, device)
                scaled_loss = loss / args.grad_accum

            scaled_loss.backward()
            running_tot += loss.item()
            running_tok += tok_loss.item()
            running_sub += sub_loss.item()
            running_n += 1

            if (micro_step % args.grad_accum != 0) and (micro_step != len(train_loader)):
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % args.log_steps == 0 or global_step == 1:
                avg_tot = running_tot / max(1, running_n)
                avg_tok = running_tok / max(1, running_n)
                avg_sub = running_sub / max(1, running_n)
                cur_lr = scheduler.get_last_lr()[0]
                eta_min = (total_opt_steps - global_step) / max(global_step / max(time.time() - t0, 1e-6), 1e-6) / 60.0
                print(
                    f"Epoch {epoch+1}/{args.num_epochs} | Step {global_step}/{total_opt_steps} | "
                    f"loss={avg_tot:.4f} (talker={avg_tok:.4f}, sub={avg_sub:.4f}) | "
                    f"grad={float(grad_norm):.2f} | lr={cur_lr:.2e} | ETA={eta_min:.1f}m",
                    flush=True,
                )
                writer.add_scalar("loss/train_total", avg_tot, global_step)
                writer.add_scalar("loss/train_talker", avg_tok, global_step)
                writer.add_scalar("loss/train_subtalker", avg_sub, global_step)
                writer.add_scalar("train/lr", cur_lr, global_step)
                running_tot = running_tok = running_sub = 0.0
                running_n = 0

            if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                if val_loader_xvec is not None and val_loader_icl is not None:
                    vx, _, _ = evaluate_val(model, val_loader_xvec, device, args.max_val_batches)
                    vi, _, _ = evaluate_val(model, val_loader_icl, device, args.max_val_batches)
                    v_mix = 0.5 * (vx + vi)
                    print(f"[Eval step {global_step}] val_xvec={vx:.4f} | val_icl={vi:.4f} | val_mix={v_mix:.4f}", flush=True)
                    writer.add_scalar("loss/val_xvec", vx, global_step)
                    writer.add_scalar("loss/val_icl", vi, global_step)
                    writer.add_scalar("loss/val_mix", v_mix, global_step)
                    if v_mix < best_val:
                        best_val = v_mix
                        save_base_checkpoint(args.init_model_path, model, run_dir / "checkpoint-best")
                log_eval_audio(qwen3tts, writer, global_step, args.eval_text, args.eval_ref_audio, args.eval_ref_text)

            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_base_checkpoint(args.init_model_path, model, run_dir / f"checkpoint-step-{global_step}")

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        if args.max_steps > 0 and global_step >= args.max_steps:
            save_base_checkpoint(args.init_model_path, model, run_dir / f"checkpoint-final-step-{global_step}")
            break
        save_base_checkpoint(args.init_model_path, model, run_dir / f"checkpoint-epoch-{epoch+1}")

    writer.close()
    print(f"Training complete! Best mixed val loss: {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
