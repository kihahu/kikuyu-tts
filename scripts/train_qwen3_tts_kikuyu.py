#!/usr/bin/env python3
"""Multi-speaker BF16 SFT for Qwen3-TTS-12Hz-1.7B-Base on Kikuyu (GB10 / SDPA).

Key upgrades over Qwen's single-speaker sample sft_12hz.py:
  - Uses native PyTorch SDPA (no flash-attn compile needed on aarch64/GB10)
  - Pre-computes per-speaker ECAPA embeddings once before training (fast & safe multi-speaker batching)
  - Preserves tts_model_type="base" and speaker_encoder weights in saved checkpoints
    so every checkpoint retains zero-shot Kikuyu voice cloning (generate_voice_clone)
  - Cosine LR schedule with linear warmup + validation loss + TensorBoard scalars & Kikuyu eval audio
"""
from __future__ import annotations

import argparse
import json
import math
import os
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


class KikuyuQwenTTSDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], processor: Any, config: Any, spk_embs: dict[str, torch.Tensor]):
        self.rows = rows
        self.processor = processor
        self.config = config
        self.spk_embs = spk_embs

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.rows[idx]
        text = f"<|im_start|>assistant\n{item['text']}<|im_end|>\n<|im_start|>assistant\n"
        text_ids = self.processor(text=text, return_tensors="pt", padding=True)["input_ids"]
        text_ids = text_ids.unsqueeze(0) if text_ids.dim() == 1 else text_ids
        audio_codes = torch.tensor(item["audio_codes"], dtype=torch.long)
        spk_emb = self.spk_embs[item["ref_audio"]]
        return {
            "text_ids": text_ids[:, :-5],  # (1, T_text)
            "audio_codes": audio_codes,    # (T_code, 16)
            "spk_emb": spk_emb,            # (D,)
        }

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        item_lengths = [b["text_ids"].shape[1] + b["audio_codes"].shape[0] for b in batch]
        max_length = max(item_lengths) + 8
        bsz, seq_len = len(batch), max_length

        input_ids = torch.zeros((bsz, seq_len, 2), dtype=torch.long)
        codec_ids = torch.zeros((bsz, seq_len, 16), dtype=torch.long)
        text_embedding_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        codec_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        attention_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
        codec_0_labels = torch.full((bsz, seq_len), -100, dtype=torch.long)

        tc = self.config.talker_config
        prefix_codec = torch.tensor(
            [
                tc.codec_nothink_id,
                tc.codec_think_bos_id,
                tc.codec_think_eos_id,
                0,  # placeholder for speaker embedding
                tc.codec_pad_id,
            ],
            dtype=torch.long,
        )

        for i, data in enumerate(batch):
            text_ids = data["text_ids"]
            audio_codecs = data["audio_codes"]
            audio_codec_0 = audio_codecs[:, 0]

            t_len = text_ids.shape[1]
            c_len = audio_codec_0.shape[0]

            # Text channel
            input_ids[i, :3, 0] = text_ids[0, :3]
            input_ids[i, 3:7, 0] = self.config.tts_pad_token_id
            input_ids[i, 7, 0] = self.config.tts_bos_token_id
            input_ids[i, 8 : 8 + t_len - 3, 0] = text_ids[0, 3:]
            input_ids[i, 8 + t_len - 3, 0] = self.config.tts_eos_token_id
            input_ids[i, 8 + t_len - 2 : 8 + t_len + c_len, 0] = self.config.tts_pad_token_id
            text_embedding_mask[i, : 8 + t_len + c_len] = True

            # Codec channel
            input_ids[i, 3:8, 1] = prefix_codec
            input_ids[i, 8 : 8 + t_len - 2, 1] = tc.codec_pad_id
            input_ids[i, 8 + t_len - 2, 1] = tc.codec_bos_id
            input_ids[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len, 1] = audio_codec_0
            input_ids[i, 8 + t_len - 1 + c_len, 1] = tc.codec_eos_token_id

            codec_0_labels[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len] = audio_codec_0
            codec_0_labels[i, 8 + t_len - 1 + c_len] = tc.codec_eos_token_id

            codec_ids[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len, :] = audio_codecs

            codec_embedding_mask[i, 3 : 8 + t_len + c_len] = True
            codec_embedding_mask[i, 6] = False  # replaced by speaker_embedding

            codec_mask[i, 8 + t_len - 1 : 8 + t_len - 1 + c_len] = True
            attention_mask[i, : 8 + t_len + c_len] = 1

        spk_embs = torch.stack([b["spk_emb"] for b in batch], dim=0)
        return {
            "input_ids": input_ids,
            "spk_embs": spk_embs,
            "attention_mask": attention_mask,
            "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
            "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
            "codec_0_labels": codec_0_labels,
            "codec_ids": codec_ids,
            "codec_mask": codec_mask,
        }


def compute_batch_loss(model: torch.nn.Module, batch: dict[str, torch.Tensor], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids = batch["input_ids"].to(device, non_blocking=True)
    codec_ids = batch["codec_ids"].to(device, non_blocking=True)
    spk_embs = batch["spk_embs"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
    text_embedding_mask = batch["text_embedding_mask"].to(device, non_blocking=True)
    codec_embedding_mask = batch["codec_embedding_mask"].to(device, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device, non_blocking=True)
    codec_0_labels = batch["codec_0_labels"].to(device, non_blocking=True)
    codec_mask = batch["codec_mask"].to(device, non_blocking=True)

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    # Fix 1: apply talker.text_projection just like generate() does
    input_text_embedding = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids)) * text_embedding_mask
    input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    input_codec_embedding[:, 6, :] = spk_embs

    input_embeddings = input_text_embedding + input_codec_embedding

    for i in range(1, 16):
        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        input_embeddings = input_embeddings + (codec_i_embedding * codec_mask.unsqueeze(-1))

    # Fix 2: pass unshifted inputs_embeds/labels so ForCausalLMLoss shifts exactly once
    outputs = model.talker(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        labels=codec_0_labels,
        output_hidden_states=True,
    )

    # Fix 3: code_predictor predicts codec_ids[t] from talker hidden state at t-1 (e.g. codec_bos -> frame 0)
    hidden_states = outputs.hidden_states[0][-1]
    talker_hidden_states = hidden_states[:, :-1, :][codec_mask[:, 1:]]
    talker_codec_ids = codec_ids[codec_mask]

    # Fix 4: code_predictor.forward_finetune logits[:, 0..14] already align 1-to-1 with codec_ids[:, 1..15]
    # (do NOT use its internal ForCausalLMLoss which shifts labels a second time)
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
            wav = np.asarray(wavs[0], dtype=np.float32)
            writer.add_audio("eval/kikuyu_sample", wav, step, sample_rate=sr)
    except Exception as exc:
        print(f"[warn] eval audio synthesis failed at step {step}: {exc}", flush=True)
    finally:
        qwen3tts.model.train()


def save_base_checkpoint(init_model_path: str, model: torch.nn.Module, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy config/tokenizer/speech_tokenizer files (skip huge model.safetensors)
    src = Path(init_model_path)
    for item in src.iterdir():
        if item.name == "model.safetensors":
            continue
        dst = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)
    # Keep speaker_encoder & tts_model_type="base" intact for zero-shot voice cloning!
    state_dict = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    save_file(state_dict, str(out_dir / "model.safetensors"))
    print(f"Saved base voice-cloning checkpoint -> {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-speaker BF16 SFT for Qwen3-TTS-12Hz-1.7B-Base on Kikuyu.")
    parser.add_argument("--init-model-path", default="models/Qwen3-TTS-12Hz-1.7B-Base-HF")
    parser.add_argument("--train-jsonl", default="data/qwen3_tts_kikuyu/train_with_codes.jsonl")
    parser.add_argument("--val-jsonl", default="data/qwen3_tts_kikuyu/val_with_codes.jsonl")
    parser.add_argument("--output-dir", default="artifacts/qwen3_tts_kikuyu_sft")
    parser.add_argument("--run-name", default="qwen3_1p7b_kik_v1")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8, help="Effective batch size = batch_size * grad_accum")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--max-val-batches", type=int, default=50)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eval-ref-audio", default="data/qwen3_tts_kikuyu/speaker_refs/waxal_Female_1.wav")
    parser.add_argument(
        "--eval-text",
        default="Nĩ ndaugire nĩ wega mũno kũmenya ũhoro ũcio, na tũkĩe na ũgima na ũmwe.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.output_dir).resolve() / args.run_name
    tb_dir = run_dir / "tb"
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    print(f"Loading Qwen3TTSModel from {args.init_model_path} (bf16, sdpa)...", flush=True)
    qwen3tts = Qwen3TTSModel.from_pretrained(
        args.init_model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=str(device),
    )
    config = AutoConfig.from_pretrained(args.init_model_path)
    model = qwen3tts.model

    # Freeze speaker_encoder (conditioning only) and train talker + code_predictor
    if hasattr(model, "speaker_encoder") and model.speaker_encoder is not None:
        model.speaker_encoder.eval()
        for p in model.speaker_encoder.parameters():
            p.requires_grad = False

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = (
        [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
        if args.val_jsonl and Path(args.val_jsonl).is_file()
        else []
    )
    print(f"Loaded {len(train_rows)} train rows, {len(val_rows)} val rows.", flush=True)

    # Precompute speaker embeddings once for all unique reference WAVs
    unique_refs = sorted({r["ref_audio"] for r in train_rows} | {r["ref_audio"] for r in val_rows})
    if (not args.eval_ref_audio or not Path(args.eval_ref_audio).is_file()) and unique_refs:
        waxal_refs = [r for r in unique_refs if "waxal_" in Path(r).name]
        args.eval_ref_audio = waxal_refs[0] if waxal_refs else unique_refs[0]
        print(f"Auto-selected eval_ref_audio: {args.eval_ref_audio}", flush=True)
    print(f"Precomputing ECAPA speaker embeddings for {len(unique_refs)} unique speakers...", flush=True)
    spk_embs: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for ref_path in unique_refs:
            mel = extract_ref_mel(ref_path).to(device=device, dtype=torch.bfloat16)
            emb = model.speaker_encoder(mel)[0].detach().cpu()
            spk_embs[ref_path] = emb
    print("Speaker embeddings cached in RAM.", flush=True)

    train_ds = KikuyuQwenTTSDataset(train_rows, qwen3tts.processor, config, spk_embs)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=train_ds.collate_fn,
        drop_last=True,
    )
    val_loader = None
    if val_rows:
        val_ds = KikuyuQwenTTSDataset(val_rows, qwen3tts.processor, config, spk_embs)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=val_ds.collate_fn,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Trainable parameters: {n_trainable / 1e6:.1f}M", flush=True)

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = steps_per_epoch * args.num_epochs
    warmup_steps = max(10, int(total_opt_steps * args.warmup_ratio))
    print(
        f"Plan: {args.num_epochs} epochs | {len(train_loader)} micro-batches/ep | "
        f"grad_accum={args.grad_accum} (eff_bs={args.batch_size * args.grad_accum}) | "
        f"total_opt_steps={total_opt_steps} | warmup={warmup_steps}",
        flush=True,
    )

    optimizer = AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    # Initial baseline eval audio & val loss before step 0
    if val_loader is not None:
        v_tot, v_tok, v_sub = evaluate_val(model, val_loader, device, args.max_val_batches)
        print(f"[Step 0 baseline] val_total={v_tot:.4f} (talker={v_tok:.4f}, sub={v_sub:.4f})", flush=True)
        writer.add_scalar("loss/val_total", v_tot, 0)
        writer.add_scalar("loss/val_talker", v_tok, 0)
        writer.add_scalar("loss/val_subtalker", v_sub, 0)
    log_eval_audio(qwen3tts, writer, 0, args.eval_text, args.eval_ref_audio)

    model.train()
    global_step = 0
    best_val = float("inf")
    running_tot, running_tok, running_sub, running_n = 0.0, 0.0, 0.0, 0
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

            is_update = (micro_step % args.grad_accum == 0) or (micro_step == len(train_loader))
            if not is_update:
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
                elapsed = time.time() - t0
                steps_per_sec = global_step / max(elapsed, 1e-6)
                eta_min = (total_opt_steps - global_step) / max(steps_per_sec, 1e-6) / 60.0
                print(
                    f"Epoch {epoch+1}/{args.num_epochs} | Step {global_step}/{total_opt_steps} | "
                    f"loss={avg_tot:.4f} (talker={avg_tok:.4f}, sub={avg_sub:.4f}) | "
                    f"grad={float(grad_norm):.2f} | lr={cur_lr:.2e} | ETA={eta_min:.1f}m",
                    flush=True,
                )
                writer.add_scalar("loss/train_total", avg_tot, global_step)
                writer.add_scalar("loss/train_talker", avg_tok, global_step)
                writer.add_scalar("loss/train_subtalker", avg_sub, global_step)
                writer.add_scalar("train/grad_norm", float(grad_norm), global_step)
                writer.add_scalar("train/lr", cur_lr, global_step)
                running_tot = running_tok = running_sub = 0.0
                running_n = 0

            if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                if val_loader is not None:
                    v_tot, v_tok, v_sub = evaluate_val(model, val_loader, device, args.max_val_batches)
                    print(
                        f"[Eval step {global_step}] val_total={v_tot:.4f} (talker={v_tok:.4f}, sub={v_sub:.4f})",
                        flush=True,
                    )
                    writer.add_scalar("loss/val_total", v_tot, global_step)
                    writer.add_scalar("loss/val_talker", v_tok, global_step)
                    writer.add_scalar("loss/val_subtalker", v_sub, global_step)
                    if v_tot < best_val:
                        best_val = v_tot
                        save_base_checkpoint(args.init_model_path, model, run_dir / "checkpoint-best")
                log_eval_audio(qwen3tts, writer, global_step, args.eval_text, args.eval_ref_audio)

            if args.save_steps > 0 and global_step % args.save_steps == 0:
                save_base_checkpoint(args.init_model_path, model, run_dir / f"checkpoint-step-{global_step}")

        # End of epoch eval & checkpoint
        if val_loader is not None:
            v_tot, v_tok, v_sub = evaluate_val(model, val_loader, device, args.max_val_batches)
            print(
                f"[End epoch {epoch+1}] val_total={v_tot:.4f} (talker={v_tok:.4f}, sub={v_sub:.4f})",
                flush=True,
            )
            writer.add_scalar("loss/val_total", v_tot, global_step)
            if v_tot < best_val:
                best_val = v_tot
                save_base_checkpoint(args.init_model_path, model, run_dir / "checkpoint-best")
        log_eval_audio(qwen3tts, writer, global_step, args.eval_text, args.eval_ref_audio)
        save_base_checkpoint(args.init_model_path, model, run_dir / f"checkpoint-epoch-{epoch+1}")

    writer.close()
    print(f"Training complete! Best val loss: {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
