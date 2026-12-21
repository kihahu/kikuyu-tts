#!/usr/bin/env python3
"""Publish kihahu/qwen3-tts-1.7b-kikuyu and kihahu/qwen3-4b-en-kik-mt to Hugging Face Hub.

Prerequisites:
    hf auth login   (or export HF_TOKEN=hf_...)

Usage:
    python scripts/publish_to_hf.py --dry-run
    python scripts/publish_to_hf.py --only all
"""
from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi


def upload_tts(api: HfApi, repo_id: str, root: Path, dry_run: bool) -> None:
    ckpt = root / "artifacts/qwen3_tts_kikuyu_sft/qwen3_1p7b_kik_80h_v1/checkpoint-step-1000"
    card = root / "docs/model_card_qwen3_tts_1p7b_kikuyu.md"
    notice = root / "NOTICE"
    numnorm = root / "scripts/kikuyu_numbers.py"
    samples = root / "artifacts/hf_release/samples"

    for p in [ckpt, card, notice, numnorm, samples]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required TTS release asset: {p}")

    print(f"\n=== TTS Release -> {repo_id} ===")
    print(f"  Weights : {ckpt}")
    print(f"  Card    : {card} -> README.md")
    print(f"  Notice  : {notice} -> NOTICE")
    print(f"  Helper  : {numnorm} -> kikuyu_numbers.py")
    print(f"  Samples : {sorted(f.name for f in samples.glob('*.wav'))}")
    if dry_run:
        return

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(ckpt),
        commit_message="Upload Qwen3-TTS-1.7B Kikuyu checkpoint-step-1000 weights",
    )
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(samples),
        path_in_repo="samples",
        commit_message="Add Kikuyu TTS audio showcase samples (including 2026 numbers comparison)",
    )
    for local_path, remote_path in [
        (card, "README.md"),
        (notice, "NOTICE"),
        (numnorm, "kikuyu_numbers.py"),
    ]:
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            commit_message=f"Upload {remote_path}",
        )
    print(f"Published TTS model -> https://huggingface.co/{repo_id}")


def upload_mt(api: HfApi, repo_id: str, root: Path, dry_run: bool) -> None:
    ckpt = root / "artifacts/qwen3_4b_en_kik_mt/qwen3_4b_lora_r64_v1/checkpoint-epoch-2"
    card = root / "docs/model_card_qwen3_4b_en_kik_mt.md"
    notice = root / "NOTICE"

    for p in [ckpt, card, notice]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required MT release asset: {p}")

    print(f"\n=== MT Release -> {repo_id} ===")
    print(f"  Adapter : {ckpt}")
    print(f"  Card    : {card} -> README.md")
    print(f"  Notice  : {notice} -> NOTICE")
    if dry_run:
        return

    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(ckpt),
        commit_message="Upload Qwen3-4B EN->Kikuyu LoRA adapter (checkpoint-epoch-2)",
    )
    for local_path, remote_path in [(card, "README.md"), (notice, "NOTICE")]:
        api.upload_file(
            repo_id=repo_id,
            repo_type="model",
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            commit_message=f"Upload {remote_path}",
        )
    print(f"Published MT model -> https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish Kikuyu TTS and EN->Kikuyu MT models to Hugging Face Hub.")
    parser.add_argument("--namespace", default="kihahu")
    parser.add_argument("--only", choices=["all", "tts", "mt"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    api = HfApi()
    if not args.dry_run:
        me = api.whoami()
        print(f"Authenticated on Hugging Face Hub as: {me.get('name')}")

    if args.only in ("all", "tts"):
        upload_tts(api, f"{args.namespace}/qwen3-tts-1.7b-kikuyu", root, args.dry_run)
    if args.only in ("all", "mt"):
        upload_mt(api, f"{args.namespace}/qwen3-4b-en-kik-mt", root, args.dry_run)


if __name__ == "__main__":
    main()
