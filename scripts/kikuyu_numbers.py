#!/usr/bin/env python3
"""Deterministic Kikuyu cardinal/year number-to-words normalizer for TTS text preprocessing."""
from __future__ import annotations

import re

UNITS = {
    0: "nothĩ",
    1: "ĩmwe",
    2: "igĩrĩ",
    3: "ithatũ",
    4: "inya",
    5: "ithano",
    6: "ithathatũ",
    7: "mũgwanja",
    8: "inyanya",
    9: "kenda",
}

TENS = {
    1: "ikũmi",
    2: "mĩrongo ĩĩrĩ",
    3: "mĩrongo ĩtatũ",
    4: "mĩrongo ĩna",
    5: "mĩrongo ĩtano",
    6: "mĩrongo ĩtandatũ",
    7: "mĩrongo mũgwanja",
    8: "mĩrongo ĩnana",
    9: "mĩrongo kenda",
}

HUNDREDS = {
    1: "igana rĩmwe",
    2: "magana meerĩ",
    3: "magana matatũ",
    4: "magana mana",
    5: "magana matano",
    6: "magana matandatũ",
    7: "magana mũgwanja",
    8: "magana manana",
    9: "magana kenda",
}

THOUSANDS = {
    1: "ngiri ĩmwe",
    2: "ngiri igĩrĩ",
    3: "ngiri ithatũ",
    4: "ngiri inya",
    5: "ngiri ithano",
    6: "ngiri ithathatũ",
    7: "ngiri mũgwanja",
    8: "ngiri inyanya",
    9: "ngiri kenda",
}

INT_RE = re.compile(r"\b\d+\b")


def int_to_kikuyu(n: int) -> str:
    if n < 0:
        return "kũrũta " + int_to_kikuyu(-n)
    if n == 0:
        return UNITS[0]
    if n > 9999:
        # Read digit-by-digit for very large numbers / phone numbers
        return " ".join(UNITS[int(d)] for d in str(n))

    parts: list[str] = []
    th, rem = divmod(n, 1000)
    if th:
        parts.append(THOUSANDS[th])
    hu, rem = divmod(rem, 100)
    if hu:
        parts.append(HUNDREDS[hu])
    te, un = divmod(rem, 10)
    if te:
        parts.append(TENS[te])
    if un:
        parts.append(UNITS[un])
    return " na ".join(parts)


def normalize_kikuyu_numbers(text: str) -> str:
    return INT_RE.sub(lambda m: int_to_kikuyu(int(m.group(0))), text)


if __name__ == "__main__":
    for sample in ["Mwaka wa 2026 nĩ watũheire mawĩra maingĩ.", "1995", "42", "100", "2022"]:
        print(f"{sample}  ->  {normalize_kikuyu_numbers(sample)}")
