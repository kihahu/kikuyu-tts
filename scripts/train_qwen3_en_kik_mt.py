#!/usr/bin/env python3
"""BF16 High-Rank LoRA fine-tuning of Qwen3-4B for English -> Kikuyu translation on GB10.

Trains with assistant-only loss masking and `enable_thinking=False` so inference outputs
direct, clean, diacritic-accurate Kikuyu without thinking-token overhead.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import sacrebleu
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

SYSTEM_PROMPT = "Translate English to Kikuyu (Gĩkũyũ) with accurate diacritics (ĩ, ũ)."


def build_prompt_ids(tokenizer: Any, en_text: str) -> list[int]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": en_text},
    ]
    res = tokenizer.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if isinstance(res, dict) or hasattr(res, "input_ids"):
        ids = res["input_ids"]
    else:
        ids = res
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


class EnKikMTDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], tokenizer: Any, max_len: int = 512):
        self.max_len = max_len
        self.eos_id = tokenizer.eos_token_id
        # Pre-tokenize once in RAM (~2s for 72k rows) so length-bucketed sampling has zero CPU stall
        prefix_ids = build_prompt_ids(tokenizer, "PLACEHOLDER")
        # Build exact template prefix & suffix around the user text for 10x faster pre-tokenization
        p_a = build_prompt_ids(tokenizer, "AAA_SPLIT_MARKER_BBB")
        marker = tokenizer.encode("AAA_SPLIT_MARKER_BBB", add_special_tokens=False)
        pos = -1
        for i in range(len(p_a) - len(marker) + 1):
            if p_a[i : i + len(marker)] == marker:
                pos = i
                break
        if pos >= 0:
            tmpl_pre = p_a[:pos]
            tmpl_suf = p_a[pos + len(marker) :]
        else:
            tmpl_pre, tmpl_suf = None, None

        self.items: list[tuple[list[int], list[int]]] = []
        self.lengths: list[int] = []
        for r in rows:
            if tmpl_pre is not None:
                en_ids = tokenizer.encode(r["en"], add_special_tokens=False)
                prompt_ids = tmpl_pre + en_ids + tmpl_suf
            else:
                prompt_ids = build_prompt_ids(tokenizer, r["en"])
            target_ids = tokenizer.encode(r["kik"], add_special_tokens=False) + [self.eos_id]
            input_ids = (prompt_ids + target_ids)[:max_len]
            labels = ([-100] * len(prompt_ids) + target_ids)[:max_len]
            self.items.append((input_ids, labels))
            self.lengths.append(len(input_ids))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        input_ids, labels = self.items[idx]
        return {"input_ids": input_ids, "labels": labels}


class LengthGroupedBatchSampler:
    """Mega-batch length-sorted sampler: cuts padding waste by ~60% while keeping batches randomized each epoch."""

    def __init__(self, lengths: list[int], batch_size: int, mega_mult: int = 64, seed: int = 42, drop_last: bool = True):
        self.lengths = lengths
        self.batch_size = batch_size
        self.mega_size = batch_size * mega_mult
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.lengths) // self.batch_size if self.drop_last else math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        import random

        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)
        batches: list[list[int]] = []
        for i in range(0, len(indices), self.mega_size):
            mega = indices[i : i + self.mega_size]
            mega.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(mega), self.batch_size):
                b = mega[j : j + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    batches.append(b)
        rng.shuffle(batches)
        yield from batches


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_len = ((max_len + 7) // 8) * 8
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        for i, item in enumerate(batch):
            n = len(item["input_ids"])
            input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


@torch.no_grad()
def evaluate_val_loss(model: torch.nn.Module, val_loader: DataLoader, device: torch.device, max_batches: int = 60) -> float:
    model.eval()
    tot, n = 0.0, 0
    for idx, batch in enumerate(val_loader):
        if max_batches > 0 and idx >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch)
        tot += out.loss.item()
        n += 1
    model.train()
    return tot / max(1, n)


@torch.no_grad()
def evaluate_bleu_chrf(
    model: torch.nn.Module,
    tokenizer: Any,
    val_rows: list[dict[str, str]],
    device: torch.device,
    n_samples: int = 64,
    batch_size: int = 16,
) -> tuple[float, float, list[tuple[str, str, str]]]:
    model.eval()
    subset = val_rows[:n_samples]
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    hyps: list[str] = []
    refs = [r["kik"] for r in subset]
    for i in range(0, len(subset), batch_size):
        chunk = subset[i : i + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": r["en"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r in chunk
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(device)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(
                **enc,
                max_new_tokens=192,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        hyps.extend([d.strip() for d in decoded])

    tokenizer.padding_side = orig_padding_side
    model.train()

    bleu = sacrebleu.corpus_bleu(hyps, [refs]).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2).score
    samples = [(subset[i]["en"], refs[i], hyps[i]) for i in range(min(3, len(subset)))]
    return bleu, chrf, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-4B LoRA for English -> Kikuyu translation.")
    parser.add_argument("--init-model-path", default="models/Qwen3-4B-HF")
    parser.add_argument("--resume-adapter", default="", help="Optional existing LoRA adapter checkpoint to warm-start from")
    parser.add_argument("--train-jsonl", default="data/en_kik_mt/train.jsonl")
    parser.add_argument("--val-jsonl", default="data/en_kik_mt/val.jsonl")
    parser.add_argument("--output-dir", default="artifacts/qwen3_4b_en_kik_mt")
    parser.add_argument("--run-name", default="qwen3_4b_lora_r64_v1")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4, help="Effective batch size = 64")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--num-epochs", type=int, default=2)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--log-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--bleu-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    run_dir = Path(args.output_dir).resolve() / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))

    print(f"Loading {args.init_model_path} in BF16 (SDPA)...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.init_model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        args.init_model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=str(device),
    )
    base_model.config.use_cache = False

    if args.resume_adapter:
        print(f"Warm-starting trainable LoRA adapter from {args.resume_adapter}...", flush=True)
        model = PeftModel.from_pretrained(base_model, args.resume_adapter, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    train_rows = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(train_rows)} train pairs, {len(val_rows)} val pairs.", flush=True)

    collate_fn = make_collate_fn(tokenizer.pad_token_id)
    print("Pre-tokenizing train & val sets for length-bucketed batching...", flush=True)
    train_ds = EnKikMTDataset(train_rows, tokenizer, args.max_len)
    val_ds = EnKikMTDataset(val_rows, tokenizer, args.max_len)
    print(f"Pre-tokenized! Median seq_len={sorted(train_ds.lengths)[len(train_ds)//2]}, max={max(train_ds.lengths)}", flush=True)

    train_sampler = LengthGroupedBatchSampler(train_ds.lengths, batch_size=args.batch_size, seed=args.seed, drop_last=True)
    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_steps = steps_per_epoch * args.num_epochs
    warmup_steps = max(20, int(total_steps * args.warmup_ratio))
    print(
        f"Plan: {args.num_epochs} epochs | eff_bs={args.batch_size * args.grad_accum} | "
        f"total_opt_steps={total_steps} | warmup={warmup_steps}",
        flush=True,
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # Step 0 zero-shot baseline
    v0 = evaluate_val_loss(model, val_loader, device)
    model.config.use_cache = True
    b0, c0, s0 = evaluate_bleu_chrf(model, tokenizer, val_rows, device, n_samples=args.bleu_samples)
    model.config.use_cache = False
    print(f"[Step 0 zero-shot] val_loss={v0:.4f} | BLEU={b0:.2f} | chrF++={c0:.2f}", flush=True)
    for en, ref, hyp in s0[:2]:
        print(f"  EN : {en[:100]}\n  REF: {ref[:100]}\n  HYP: {hyp[:100]}", flush=True)
    writer.add_scalar("val/loss", v0, 0)
    writer.add_scalar("val/bleu", b0, 0)
    writer.add_scalar("val/chrf++", c0, 0)

    best_chrf = c0
    global_step = 0
    running_loss, running_n = 0.0, 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(args.num_epochs):
        for micro_step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            loss.backward()
            running_loss += out.loss.item()
            running_n += 1

            is_update = (micro_step % args.grad_accum == 0) or (micro_step == len(train_loader))
            if not is_update:
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % args.log_steps == 0 or global_step == 1:
                avg_l = running_loss / max(1, running_n)
                cur_lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                eta_min = (total_steps - global_step) / max(global_step / max(elapsed, 1e-6), 1e-6) / 60.0
                print(
                    f"Epoch {epoch+1}/{args.num_epochs} | Step {global_step}/{total_steps} | "
                    f"loss={avg_l:.4f} | grad={float(grad_norm):.2f} | lr={cur_lr:.2e} | ETA={eta_min:.1f}m",
                    flush=True,
                )
                writer.add_scalar("train/loss", avg_l, global_step)
                writer.add_scalar("train/lr", cur_lr, global_step)
                running_loss, running_n = 0.0, 0

            if args.eval_steps > 0 and global_step % args.eval_steps == 0:
                vl = evaluate_val_loss(model, val_loader, device)
                model.config.use_cache = True
                bleu, chrf, samples = evaluate_bleu_chrf(model, tokenizer, val_rows, device, n_samples=args.bleu_samples)
                model.config.use_cache = False
                print(f"[Eval step {global_step}] val_loss={vl:.4f} | BLEU={bleu:.2f} | chrF++={chrf:.2f}", flush=True)
                for en, ref, hyp in samples[:2]:
                    print(f"  EN : {en[:100]}\n  REF: {ref[:100]}\n  HYP: {hyp[:100]}", flush=True)
                writer.add_scalar("val/loss", vl, global_step)
                writer.add_scalar("val/bleu", bleu, global_step)
                writer.add_scalar("val/chrf++", chrf, global_step)
                ckpt_dir = run_dir / f"checkpoint-step-{global_step}"
                model.save_pretrained(ckpt_dir)
                tokenizer.save_pretrained(ckpt_dir)
                if chrf > best_chrf:
                    best_chrf = chrf
                    best_dir = run_dir / "checkpoint-best"
                    model.save_pretrained(best_dir)
                    tokenizer.save_pretrained(best_dir)
                    print(f"  -> New best chrF++={best_chrf:.2f} saved to {best_dir}", flush=True)

        # End of epoch eval & save
        vl = evaluate_val_loss(model, val_loader, device)
        model.config.use_cache = True
        bleu, chrf, samples = evaluate_bleu_chrf(model, tokenizer, val_rows, device, n_samples=args.bleu_samples)
        model.config.use_cache = False
        print(f"[End epoch {epoch+1}] val_loss={vl:.4f} | BLEU={bleu:.2f} | chrF++={chrf:.2f}", flush=True)
        writer.add_scalar("val/loss", vl, global_step)
        writer.add_scalar("val/bleu", bleu, global_step)
        writer.add_scalar("val/chrf++", chrf, global_step)
        ep_dir = run_dir / f"checkpoint-epoch-{epoch+1}"
        model.save_pretrained(ep_dir)
        tokenizer.save_pretrained(ep_dir)
        if chrf > best_chrf:
            best_chrf = chrf
            best_dir = run_dir / "checkpoint-best"
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            print(f"  -> New best chrF++={best_chrf:.2f} saved to {best_dir}", flush=True)

    writer.close()
    print(f"Training complete! Best chrF++={best_chrf:.2f}", flush=True)


if __name__ == "__main__":
    main()
