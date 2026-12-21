#!/usr/bin/env python3
"""Prepare clean, deduplicated, leak-free EN->Kikuyu parallel corpus for MT fine-tuning.

Combines:
  - karanjaxyz/kikuyu-tts-filtered (modern spoken/technical EN<->KIK, speaker-disjoint splits)
  - KnoxDevelopers/english_kikuyu_sentence_pair_dataset (literary/classical EN<->KIK)

Held-out val & test splits come strictly from karanjaxyz/kikuyu-tts-filtered validation/test
with zero exact-match overlap against train.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

from datasets import load_dataset

SPACE_RE = re.compile(r"\s+")


def clean_str(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = SPACE_RE.sub(" ", s).strip()
    return s


def is_valid_pair(en: str, kik: str) -> bool:
    if not en or not kik:
        return False
    if len(en) < 4 or len(kik) < 4:
        return False
    if len(en) > 1000 or len(kik) > 1000:
        return False
    if en.lower() == kik.lower():
        return False
    ratio = len(kik) / max(len(en), 1)
    if ratio < 0.35 or ratio > 3.5:
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare EN->Kikuyu parallel MT dataset.")
    parser.add_argument("--output-dir", default="data/en_kik_mt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    anv = load_dataset("karanjaxyz/kikuyu-tts-filtered", "speaker_disjoint")
    knox = load_dataset("KnoxDevelopers/english_kikuyu_sentence_pair_dataset")["train"]

    def extract_unique(split_ds, en_col: str, kik_col: str, source: str, forbidden_en: set[str]):
        rows = []
        seen = set()
        for r in split_ds:
            en = clean_str(r.get(en_col) or "")
            kik = clean_str(r.get(kik_col) or "")
            if not is_valid_pair(en, kik):
                continue
            key_en = en.lower()
            if key_en in forbidden_en or (key_en, kik.lower()) in seen:
                continue
            seen.add((key_en, kik.lower()))
            rows.append({"en": en, "kik": kik, "source": source})
        return rows

    # Build held-out val & test FIRST so train never leaks any eval sentence
    val_rows = extract_unique(anv["validation"], "translatedText", "actualSentence", "anv_val", set())
    val_en = {r["en"].lower() for r in val_rows}
    test_rows = extract_unique(anv["test"], "translatedText", "actualSentence", "anv_test", val_en)
    eval_en = val_en | {r["en"].lower() for r in test_rows}

    anv_train = extract_unique(anv["train"], "translatedText", "actualSentence", "anv_train", eval_en)
    knox_train = extract_unique(knox, "English", "Kikuyu", "knox_literary", eval_en)

    # Deduplicate across train sources
    seen_train = set()
    train_rows = []
    for r in anv_train + knox_train:
        k = (r["en"].lower(), r["kik"].lower())
        if k in seen_train:
            continue
        seen_train.add(k)
        train_rows.append(r)

    rng = random.Random(args.seed)
    rng.shuffle(train_rows)

    for name, rows in [("train.jsonl", train_rows), ("val.jsonl", val_rows), ("test.jsonl", test_rows)]:
        p = out_dir / name
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_rows),
        "train_anv": sum(1 for r in train_rows if r["source"] == "anv_train"),
        "train_knox_literary": sum(1 for r in train_rows if r["source"] == "knox_literary"),
        "train_diacritic_pct": round(100.0 * sum(1 for r in train_rows if ("ĩ" in r["kik"] or "ũ" in r["kik"])) / max(1, len(train_rows)), 1),
        "val_total": len(val_rows),
        "test_total": len(test_rows),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
