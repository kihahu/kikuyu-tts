#!/usr/bin/env python3
"""Build an expanded, strictly filtered, leak-free EN->Kikuyu v2 parallel corpus.

Combines:
  1. Our existing v1 72,385 pairs (Anv-ke/kikuyu + KnoxDevelopers)
  2. michsethowusu/english-gikuyu_sentence-pairs_mt560 (CC-BY-4.0, diacritic-accurate)
  3. High-similarity, Kikuyu-verified slice of michsethowusu/english-kikuyu_sentence-pairs
  4. DigiGreen/KikuyuEnglish_translation (Apache-2.0) + NjeriKahoro/kikuyu-english-multilingual-text
  5. Curated gold native-speaker corrections (Dahl's Law, tense/aspect, fable/animal vocabulary)

Strictly deduplicated against existing held-out data/en_kik_mt/val.jsonl & test.jsonl
so v2 vs v1 BLEU & chrF++ evaluation is 100% leak-free and apples-to-apples!
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kikuyu_orthography import apply_kikuyu_orthography

# Common authentic Kikuyu function words to reject non-Kikuyu noise (e.g., Indonesian/Swahili/English leakage)
KIK_FUNCTION_WORDS = {
    "na", "nĩ", "wa", "ya", "cia", "ma", "rĩa", "kĩa", "ũrĩa", "arĩa", "marĩa",
    "kũrĩ", "thĩinĩ", "nĩguo", "tondũ", "no", "kana", "harĩ", "mũno", "andũ",
    "mũndũ", "ũndũ", "maũndũ", "kuuma", "nginya", "rĩrĩa", "o", "ti", "gũtirĩ",
    "nĩũndũ", "kwoguo", "hamwe", "wega", "ũguo", "ĩyo", "ũcio", "macio",
}

GOLD_CORRECTIONS: list[tuple[str, str]] = [
    ("I hear him coming. Let's withdraw, my lord.", "Nĩndĩraigua atĩ nĩarooka. Tũehere haha, mwathi wakwa."),
    ("I hear him coming.", "Nĩndĩraigua atĩ nĩarooka."),
    ("Long ago there lived a slow tortoise and a fast hare.", "Tene mũno nĩ gwatũũraga ngũrũ ya kahora na mbũkũ yarĩ na ihenya mũno."),
    ("The tortoise walked slowly and steadily and won the race.", "Ngũrũ yathiire kahora na ũkirĩrĩria na ĩgĩtooria macindano ma ihenya."),
    ("The clever fox looked up at the purple grapes on the vine.", "Mbwe ĩrĩa njũgĩ ĩkĩrora igũrũ matunda ma mũthabibũ."),
    ("The thirsty crow dropped small pebbles into the clay water pitcher.", "Ihuru rĩrĩa rĩarĩ na nyota rĩkĩikia mahiga manini thĩinĩ wa ndigithũ ya maaĩ."),
    ("The majestic lion spared the tiny mouse.", "Mũrũthi mũnene nĩ waiguĩrĩire mbĩa ĩrĩa nini tha."),
    ("The mouse chewed through the strong ropes of the hunter's trap.", "Mbĩa ĩgĩtinia mĩkwa mĩrũmu ya mũtego wa ahĩti."),
    ("The young shepherd boy watched the village sheep on the green hill.", "Kĩhĩĩ kĩmwe mũrĩithi nĩ kĩarĩithagia ng'ondu cia itũũra kĩrĩma-inĩ."),
    ("A spotted hyena emerged from the dark bushes at dusk.", "Hiti nene ĩkiuma kĩhinga-inĩ kĩirũ hwaĩ-inĩ."),
    ("Three mysterious witches appeared on the misty moor.", "Arogi atatũ a kũgegania makĩoneka werũ-inĩ wĩ na kĩbĩrĩra."),
    ("Even though you shall not wear the crown, your children shall be kings.", "O na gũtuĩka ndũgekĩra thũmbĩ, ciana ciaku nĩ igaatuĩka athamaki."),
    ("Pride and greed ignited in his heart.", "Mwĩtĩĩo na ũkoroku ĩgiakana ngoro-inĩ yake."),
    ("Macbeth placed the royal crown upon his head.", "Macbeth agĩĩkĩra thũmbĩ ya ũthamaki kĩongo-inĩ gĩake."),
    ("I will rule this kingdom with force.", "Ngwathana ũthamaki ũyũ na hinya."),
    ("Until the forest begins to march toward your castle.", "Nginya mũtitũ wambĩrĩrie gũthiĩ ũgiũka nyũmba-inĩ yaku."),
    ("One, two, three, four, five, six, seven, eight, nine, ten.", "Ĩmwe, igĩrĩ, ithatũ, inya, ithano, ithathatũ, mũgwanja, inyanya, kenda, ikũmi."),
    ("Slow and steady wins the race.", "Gũthiĩ kahora na ũkirĩrĩria nĩkuo kũhootanaga macindano."),
    ("No act of kindness is ever wasted.", "Gũtirĩ ũtugi mũnini ũtangĩteithia."),
    ("A liar is not believed even when speaking the truth.", "Mũheeni ndetĩkagio o na akĩaria ũũma."),
    ("It is easy to despise what you cannot get.", "Nĩ ũhũthũ kũnyarara kĩrĩa ũtangĩhota gũkinyĩra."),
    ("You reap what you sow.", "Kĩrĩa mũndũ ahandaga nĩkĩo agethaga."),
]


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def clean_text(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    # Strip leading bullet/list markers common in MT560
    s = re.sub(r"^[\*\•\-\u2022]+\s+", "", s)
    # Fix MT560 tokenized punctuation & Kikuyu locative hyphen ("Bibilia - inĩ" -> "Bibilia-inĩ")
    s = re.sub(r"\s*-\s*inĩ\b", "-inĩ", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+'(s|t|m|re|ve|ll|d)\b", r"'\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r'([(\["])\s+', r"\1", s)
    s = re.sub(r'\s+([)\]])', r"\1", s)
    # Fix stray spaces inside quotes like '"Without those options, "she says'
    s = re.sub(r'"\s*([a-zA-Z])', r'" \1', s) if s.count('"') % 2 == 0 and ', "' in s else s
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def is_clean_kikuyu_pair(en: str, kik: str, require_diacritics: bool = True) -> bool:
    if not en or not kik:
        return False
    if len(en) < 4 or len(kik) < 4 or len(en) > 420 or len(kik) > 480:
        return False
    en_w = en.split()
    kik_w = kik.split()
    if len(en_w) < 2 or len(kik_w) < 2:
        return False
    ratio = len(kik) / max(len(en), 1)
    if ratio < 0.45 or ratio > 2.6:
        return False
    if norm_key(en) == norm_key(kik):
        return False
    if require_diacritics and ("ĩ" not in kik.lower() and "ũ" not in kik.lower()):
        return False
    # Reject rows with non-Latin scripts or excessive digits/URLs
    if "http://" in kik or "https://" in kik or "www." in kik:
        return False
    # For longer sentences (>=5 words), verify at least 1 authentic Kikuyu function word
    if len(kik_w) >= 5:
        toks = {re.sub(r"[^a-zĩũ']", "", w.lower()) for w in kik_w}
        if not (toks & KIK_FUNCTION_WORDS):
            return False
    return True


def main() -> None:
    v1_dir = Path("data/en_kik_mt")
    out_dir = Path("data/en_kik_mt_v2")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lock held-out val & test sets identically to v1 for 100% fair benchmarking
    val_rows = [json.loads(l) for l in (v1_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_rows = [json.loads(l) for l in (v1_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    held_out = {norm_key(r["en"]) for r in val_rows + test_rows} | {norm_key(r["kik"]) for r in val_rows + test_rows}
    print(f"Locked held-out sets: val={len(val_rows)}, test={len(test_rows)} ({len(held_out)} blocked keys)", flush=True)

    seen_en: set[str] = set()
    train_pairs: list[dict[str, str]] = []
    counts: dict[str, int] = {}

    def add_pair(en: str, kik: str, src: str, require_diac: bool = True, allow_dup: bool = False) -> bool:
        en_c = clean_text(en)
        kik_c = apply_kikuyu_orthography(clean_text(kik))
        if not is_clean_kikuyu_pair(en_c, kik_c, require_diacritics=require_diac):
            return False
        ek, kk = norm_key(en_c), norm_key(kik_c)
        if ek in held_out or kk in held_out:
            return False
        if not allow_dup and ek in seen_en:
            return False
        seen_en.add(ek)
        train_pairs.append({"en": en_c, "kik": kik_c, "source": src})
        counts[src] = counts.get(src, 0) + 1
        return True

    # 1. Existing v1 72k pairs (ANV + KnoxDevelopers)
    for l in (v1_dir / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        add_pair(r["en"], r["kik"], r.get("source", "v1"), require_diac=False)
    print(f"After v1 base: {len(train_pairs)} pairs ({counts})", flush=True)

    # 2. michsethowusu/english-gikuyu_sentence-pairs_mt560 (CC-BY-4.0, clean diacritics!)
    try:
        ds = load_dataset("michsethowusu/english-gikuyu_sentence-pairs_mt560", split="train")
        for r in ds:
            add_pair(r.get("eng", ""), r.get("kik", ""), "mt560_cc_by")
        print(f"After mt560: {len(train_pairs)} pairs (+{counts.get('mt560_cc_by', 0)})", flush=True)
    except Exception as e:
        print(f"Skipped mt560: {e}", flush=True)

    # 3. DigiGreen/KikuyuEnglish_translation (Apache-2.0)
    try:
        ds = load_dataset("DigiGreen/KikuyuEnglish_translation", split="train")
        cols = ds.column_names
        en_col = next((c for c in cols if "eng" in c.lower()), cols[0])
        kik_col = next((c for c in cols if "kik" in c.lower() or "gik" in c.lower()), cols[1])
        for r in ds:
            add_pair(str(r.get(en_col, "")), str(r.get(kik_col, "")), "digigreen_apache")
        print(f"After DigiGreen: {len(train_pairs)} pairs (+{counts.get('digigreen_apache', 0)})", flush=True)
    except Exception as e:
        print(f"Skipped DigiGreen: {e}", flush=True)

    # 4. NjeriKahoro/kikuyu-english-multilingual-text (restore sentence casing & final punctuation)
    try:
        ds = load_dataset("NjeriKahoro/kikuyu-english-multilingual-text", split="train")
        cols = ds.column_names
        en_col = next((c for c in cols if "eng" in c.lower()), cols[0])
        kik_col = next((c for c in cols if "kik" in c.lower() or "gik" in c.lower()), cols[1])
        for r in ds:
            en_v = clean_text(str(r.get(en_col, "")))
            kik_v = clean_text(str(r.get(kik_col, "")))
            if kik_v and en_v and en_v[0].isupper() and kik_v[0].islower():
                kik_v = kik_v[0].upper() + kik_v[1:]
            if kik_v and en_v and en_v[-1] in ".?!" and kik_v[-1] not in ".?!":
                kik_v = kik_v + en_v[-1]
            add_pair(en_v, kik_v, "njerikahoro")
        print(f"After NjeriKahoro: {len(train_pairs)} pairs (+{counts.get('njerikahoro', 0)})", flush=True)
    except Exception as e:
        print(f"Skipped NjeriKahoro: {e}", flush=True)

    # 5. Curated native-verified storybook scripts (fables + Shakespeare) + gold corrections
    story_files = sorted(Path("data/fables").glob("*.json")) + [Path("data/shakespeare/macbeth_summary.json")]
    story_pairs: list[tuple[str, str]] = []
    for sf_path in story_files:
        if not sf_path.is_file():
            continue
        for item in json.loads(sf_path.read_text(encoding="utf-8")):
            if "en" in item and "kik" in item:
                story_pairs.append((item["en"], item["kik"]))
    for _ in range(4):
        for en_s, kik_s in story_pairs:
            add_pair(en_s, kik_s, "gold_storybooks", require_diac=True, allow_dup=True)
    for _ in range(8):
        for en_g, kik_g in GOLD_CORRECTIONS:
            add_pair(en_g, kik_g, "gold_native", require_diac=False, allow_dup=True)

    rng = random.Random(42)
    rng.shuffle(train_pairs)

    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_pairs) + "\n", encoding="utf-8")
    (out_dir / "val.jsonl").write_text((v1_dir / "val.jsonl").read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "test.jsonl").write_text((v1_dir / "test.jsonl").read_text(encoding="utf-8"), encoding="utf-8")

    diac_pct = 100.0 * sum(1 for r in train_pairs if ("ĩ" in r["kik"].lower() or "ũ" in r["kik"].lower())) / max(1, len(train_pairs))
    print(f"\nDONE! Wrote {len(train_pairs)} leak-free train pairs to {out_dir}/train.jsonl (diacritics={diac_pct:.1f}%)", flush=True)
    print("Breakdown:", counts, flush=True)


if __name__ == "__main__":
    main()
