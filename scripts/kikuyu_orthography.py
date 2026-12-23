#!/usr/bin/env python3
"""Deterministic Kikuyu (Gĩkũyũ) orthography & Dahl's Law validator/fixer.

Enforces Kikuyu Dahl's Law (prefix `k` voices to `g` before stems containing voiceless
consonants `k`, `t`, `c`, `th`), fixes common double-vowel & spelling slips caught in
native-speaker listening audits, and flags overly long unspaced compound verbs.
"""
from __future__ import annotations

import re

# Targeted lexical/orthographic corrections confirmed by native-speaker audits
EXACT_WORD_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\baroogi\b", re.IGNORECASE), "arogi"),
    (re.compile(r"\bmũroogi\b", re.IGNORECASE), "mũrogi"),
    (re.compile(r"\bndũkeekĩra\b", re.IGNORECASE), "ndũgekĩra"),
    (re.compile(r"\bna ũhinya\b", re.IGNORECASE), "na hinya"),
]

# Dahl's Law in Kikuyu verbal prefixes (-kĩ-, -ke-, -kũ-):
# When the next syllable starts with (or contains immediately after a vowel) a voiceless
# obstruent (k, t, c, th), the prefix `k` MUST voice to `g`:
#   akĩĩkĩra  -> agĩĩkĩra
#   ikĩakana  -> ĩgiakana / igiakana
#   ũkĩũka    -> ũgiũka
#   ĩkĩtinia  -> ĩgĩtinia
#   ndũkeekĩra -> ndũgekĩra
DAHLS_LAW_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Glide-reduced -kĩ-/-ki- before a/o/u/ũ + voiceless consonant: ĩkĩakana -> ĩgiakana, ũkĩũka -> ũgiũka
    (re.compile(r"\b(a|ĩ|i|ũ|u|tũ|mũ|ma|ci|rĩ|gĩ)k[ĩi]([aoũu](?:k|t|c|th))", re.IGNORECASE), r"\1gi\2"),
    # Subject + -kĩ- + ĩ/i-initial stem whose first consonant is voiceless: akĩĩkĩra -> agĩĩkĩra
    (re.compile(r"\b(a|ĩ|i|ũ|u|m|tũ|mũ|ma|ci|rĩ|kĩ|gĩ)kĩ([ĩie](?:k|t|c|th))", re.IGNORECASE), r"\1gĩ\2"),
    # Subject + -kĩ- + voiceless consonant directly: ĩkĩtinia -> ĩgĩtinia, akĩkora -> agĩkora
    (re.compile(r"\b(a|ĩ|i|ũ|u|tũ|mũ|ma|ci|rĩ|gĩ)kĩ(k|t|c|th)", re.IGNORECASE), r"\1gĩ\2"),
    # Negative/future -ke- before voiceless consonant: ndũkekĩra -> ndũgekĩra
    (re.compile(r"\b(ndũ|tũti|mati|ati)ke([aieoũĩ]{0,2}(?:k|t|c|th))", re.IGNORECASE), r"\1ge\2"),
    # Reverse Dahl's Law: -gĩ- must revert to -kĩ- before voiced stems (mb, g, h, etc.):
    # rĩgĩũmbũka -> rĩkĩũmbũka, ĩgĩgeria -> ĩkĩgeria, ĩgĩhuumaga -> ĩkĩhuumaga
    (re.compile(r"\b(a|ĩ|i|ũ|u|tũ|mũ|ma|ci|rĩ|gĩ)gĩ(ũmbũk|geria|huum)", re.IGNORECASE), r"\1kĩ\2"),
]


def _preserve_case(orig: str, repl: str) -> str:
    if orig.isupper():
        return repl.upper()
    if orig and orig[0].isupper():
        return repl[0].upper() + repl[1:]
    return repl


def apply_kikuyu_orthography(text: str) -> str:
    """Apply deterministic Kikuyu Dahl's Law and confirmed lexical spelling fixes."""
    out = text
    for pat, repl in EXACT_WORD_FIXES:
        out = pat.sub(lambda m, r=repl: _preserve_case(m.group(0), r), out)
    for pat, repl in DAHLS_LAW_PATTERNS:
        out = pat.sub(repl, out)
    return out


# TTS-only pronunciation hints for foreign/English proper names whose spelling causes
# Kikuyu soft-b (/β/) drift (e.g. Banquo -> 'Fakuo'/'Pakuo'), while keeping display subtitles intact.
TTS_PROPER_NOUN_HINTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bBanquo\b"), "Banko"),
    # Prevent Swahili 'ch' (/tʃ/) drift on Kikuyu 'c' (/ʃ/, 'sh') cognates
    (re.compile(r"canjamũk", re.IGNORECASE), "shanjamũk"),
]


def apply_tts_pronunciation_hints(text: str) -> str:
    """Apply TTS-only proper-noun phonetic hints without altering display subtitles."""
    out = text
    for pat, repl in TTS_PROPER_NOUN_HINTS:
        out = pat.sub(repl, out)
    return out


def audit_kikuyu_text(text: str) -> list[str]:
    """Return human-readable warnings for potential TTS/orthography issues."""
    warnings: list[str] = []
    fixed = apply_kikuyu_orthography(text)
    if fixed != text:
        warnings.append(f"Auto-fixed orthography/Dahl's Law:\n  before: {text}\n  after : {fixed}")
    for word in re.findall(r"[A-Za-zĨĩŨũ']+", fixed):
        if len(word) >= 15 and "-" not in word:
            warnings.append(f"Long unspaced compound ({len(word)} chars): '{word}' — consider splitting for clearer TTS rhythm")
    return warnings


if __name__ == "__main__":
    tests = [
        ("aroogi atatũ", "arogi atatũ"),
        ("ndũkeekĩra thũmbĩ", "ndũgekĩra thũmbĩ"),
        ("ĩkĩakana ngoro-inĩ", "ĩgiakana ngoro-inĩ"),
        ("akĩĩkĩra thũmbĩ", "agĩĩkĩra thũmbĩ"),
        ("ũkĩũka nyũmba-inĩ", "ũgiũka nyũmba-inĩ"),
        ("ĩkĩtinia mĩkwa", "ĩgĩtinia mĩkwa"),
        ("ũthamaki ũyũ na ũhinya", "ũthamaki ũyũ na hinya"),
    ]
    for src, exp in tests:
        got = apply_kikuyu_orthography(src)
        status = "OK" if got == exp else f"DIFF (expected {exp!r})"
        print(f"  {src:26s} -> {got:26s} [{status}]")
