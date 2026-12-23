#!/usr/bin/env python3
"""Curate an intonation-rich, expressive Kikuyu refinement subset from existing local 80h data.

Joins `data/qwen3_tts_kikuyu_80h/train_with_codes.jsonl` with domain metadata in
`data/kikuyu_tts_filtered_raw/speaker_disjoint_audio/train/*.parquet` and builds a balanced
refinement dataset (~24k rows) emphasizing:
  - Expressive domains: Everyday Scenarios, Extempore Stories, Customer Care, Role Play
  - Prosodic variety: Questions (`?`), exclamations (`!`), multi-clause phrasing (`,`, `;`)
  - Retention anchors: Clean Waxal studio clips + stratified sample across all other domains/speakers
    so studio voice clarity and pronunciation remain razor-sharp while intonation & ICL recover.
"""
from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

EXPRESSIVE_DOMAINS = {
    "Everyday Scenarios",
    "Extempore Stories",
    "Customer Care Scenarios",
    "Role Play Conversations",
}


def load_domain_map(anv_dir: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation"):
        split_dir = anv_dir / split
        if not split_dir.is_dir():
            continue
        for shard in sorted(split_dir.glob("*.parquet")):
            pf = pq.ParquetFile(shard)
            cols = [c for c in ("mediaPathId", "domain", "sentenceDialect", "sentenceSource") if c in pf.schema_arrow.names]
            if "mediaPathId" not in cols:
                continue
            table = pq.read_table(shard, columns=cols)
            for row in table.to_pylist():
                mid = str(row.get("mediaPathId") or "")
                if mid:
                    meta[mid] = {
                        "domain": row.get("domain") or "unspecified",
                        "dialect": row.get("sentenceDialect") or "",
                        "sentence_source": row.get("sentenceSource") or "",
                    }
    return meta


def is_prosodically_rich(text: str, domain: str, dur: float) -> tuple[bool, str]:
    if "?" in text:
        return True, "question"
    if "!" in text:
        return True, "exclamation"
    if domain in EXPRESSIVE_DOMAINS:
        return True, f"domain:{domain}"
    if ("," in text or ";" in text) and dur >= 4.0:
        return True, "multi_clause"
    return False, "standard"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build expressive Kikuyu refinement subset from local 80h JSONL.")
    parser.add_argument("--train-jsonl", default="data/qwen3_tts_kikuyu_80h/train_with_codes.jsonl")
    parser.add_argument("--val-jsonl", default="data/qwen3_tts_kikuyu_80h/val_with_codes.jsonl")
    parser.add_argument("--anv-dir", default="data/kikuyu_tts_filtered_raw/speaker_disjoint_audio")
    parser.add_argument("--output-dir", default="data/qwen3_tts_kikuyu_expressive")
    parser.add_argument("--retention-anv-rows", type=int, default=6500, help="Stratified retention rows from standard ANV domains")
    parser.add_argument("--question-repeat", type=int, default=2, help="Upweight factor for question (`?`) utterances")
    parser.add_argument("--waxal-max-per-spk", type=int, default=120, help="Cap flat studio Waxal clips per speaker (keep clean timbre without flattening prosody)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading ANV domain metadata from {args.anv_dir}...", flush=True)
    domain_map = load_domain_map(Path(args.anv_dir))
    print(f"Indexed {len(domain_map):,} ANV mediaPathId metadata records.", flush=True)

    raw_train = [json.loads(l) for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_val = [json.loads(l) for l in Path(args.val_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Deduplicate Waxal (which was repeated 3x in 80h prep) before balanced re-sampling
    seen_waxal: set[tuple[str, str]] = set()
    waxal_by_spk: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    expressive_rows: list[dict[str, Any]] = []
    question_rows: list[dict[str, Any]] = []
    standard_anv_rows: list[dict[str, Any]] = []
    tag_counts = collections.Counter()

    for r in raw_train:
        src = r.get("source", "")
        txt = (r.get("text") or "").strip()
        dur = float(r.get("duration_sec") or 0.0)
        if not txt or dur < 1.2:
            continue

        if src == "waxal":
            key = (r.get("audio", ""), txt)
            if key in seen_waxal:
                continue
            seen_waxal.add(key)
            r["prosody_tag"] = "waxal_question" if "?" in txt else "waxal_studio"
            waxal_by_spk[r["speaker_id"]].append(r)
            continue

        meta = domain_map.get(r.get("audio", ""), {})
        dom = meta.get("domain", "unspecified")
        r["domain"] = dom
        rich, tag = is_prosodically_rich(txt, dom, dur)
        r["prosody_tag"] = tag
        tag_counts[tag] += 1

        if tag in ("question", "exclamation"):
            question_rows.append(r)
        elif rich:
            expressive_rows.append(r)
        else:
            standard_anv_rows.append(r)

    # Assemble curated refinement training set
    selected: list[dict[str, Any]] = []
    # 1. All expressive-domain + multi-clause rows
    selected.extend(expressive_rows)
    # 2. Questions & exclamations (upweighted so `?` and `!` intonation is well-represented)
    for _ in range(max(1, args.question_repeat)):
        selected.extend(question_rows)
    # 3. Balanced Waxal studio retention (keep all Waxal questions + capped studio anchors per speaker)
    waxal_selected = 0
    for spk, items in sorted(waxal_by_spk.items()):
        qs = [x for x in items if "?" in x["text"]]
        others = [x for x in items if "?" not in x["text"]]
        rng.shuffle(others)
        chosen = qs + others[: max(0, args.waxal_max_per_spk - len(qs))]
        selected.extend(chosen)
        waxal_selected += len(chosen)
    # 4. Stratified retention sample from standard ANV domains across speakers
    rng.shuffle(standard_anv_rows)
    retention_chosen = standard_anv_rows[: args.retention_anv_rows]
    selected.extend(retention_chosen)

    rng.shuffle(selected)

    # Build a rich validation set: keep all existing val rows + mark questions/expressive
    val_out: list[dict[str, Any]] = []
    for r in raw_val:
        meta = domain_map.get(r.get("audio", ""), {})
        dom = meta.get("domain", "unspecified")
        r["domain"] = dom
        _, tag = is_prosodically_rich(r.get("text", ""), dom, float(r.get("duration_sec") or 0.0))
        r["prosody_tag"] = tag
        val_out.append(r)

    train_out_path = out_dir / "train_with_codes.jsonl"
    val_out_path = out_dir / "val_with_codes.jsonl"
    with train_out_path.open("w", encoding="utf-8") as fh:
        for r in selected:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_out_path.open("w", encoding="utf-8") as fh:
        for r in val_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save a clean expressive reference text sidecar for Waxal Male 1 (first Waxal Male_1 utterance ~5s)
    # AND pick an expressive multi-clause speaker reference for ICL testing
    waxal_m1_items = [x for x in waxal_by_spk.get("waxal_Male_1", []) if 4.5 <= x.get("duration_sec", 0) <= 7.5]
    icl_ref_info: dict[str, Any] = {}
    if waxal_m1_items:
        best_m1 = min(waxal_m1_items, key=lambda x: abs(x.get("duration_sec", 6.0) - 6.0))
        icl_ref_info["waxal_Male_1_sample"] = {
            "audio": best_m1["audio"],
            "text": best_m1["text"],
            "duration_sec": best_m1["duration_sec"],
        }

    q_final = sum(1 for r in selected if "?" in r["text"])
    c_final = sum(1 for r in selected if "," in r["text"] or ";" in r["text"])
    unique_spks = len({r["speaker_id"] for r in selected})
    summary = {
        "source_train_rows": len(raw_train),
        "raw_anv_tag_counts": dict(tag_counts),
        "selected_train_rows": len(selected),
        "selected_train_hours": round(sum(float(r.get("duration_sec") or 0.0) for r in selected) / 3600.0, 2),
        "selected_unique_speakers": unique_spks,
        "breakdown": {
            "expressive_and_multiclause": len(expressive_rows),
            "questions_exclamations_x_repeat": len(question_rows) * max(1, args.question_repeat),
            "waxal_studio_retention": waxal_selected,
            "standard_anv_retention": len(retention_chosen),
        },
        "final_question_pct": round(100.0 * q_final / max(1, len(selected)), 1),
        "final_multiclause_pct": round(100.0 * c_final / max(1, len(selected)), 1),
        "val_rows": len(val_out),
        "icl_ref_info": icl_ref_info,
        "train_jsonl": str(train_out_path),
        "val_jsonl": str(val_out_path),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
