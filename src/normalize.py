"""Text normalizers and script helpers shared by preprocessing and inference.

Inference MUST call `normalize_franco` exactly as preprocessing does.

Both normalizers keep newlines (they only collapse horizontal whitespace and
strip spaces around line breaks), so they can run on a whole document before
it is split into lines and sentences. On a single segment (no newline) this is
the same as a full whitespace collapse.
"""
from __future__ import annotations

import re
import unicodedata

# Zero-width and bidi control characters (incl. ZWJ/ZWNJ, BOM, soft hyphen,
# Arabic letter mark).
ZERO_WIDTH_RE = re.compile("[­؜᠎​-‏‪-‮⁠-⁤⁦-⁩﻿]")
TATWEEL = "ـ"
# Tashkeel: fathatan..sukun, extended marks, superscript alef.
# Deliberately NOT stripped: U+0653-U+0655 (madda / hamza above / hamza below),
# because they can carry hamza forms we must keep.
TASHKEEL_RE = re.compile("[ً-ْٖ-ٰٞ]")
HSPACE_RE = re.compile(r"[^\S\n]+")          # any whitespace except \n
SPACE_AROUND_NL_RE = re.compile(r" ?\n ?")

# Arabic letters/blocks, used for the "Arabic in Franco" filter.
ARABIC_RE = re.compile("[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
LATIN_LETTER_RE = re.compile("[A-Za-z]")


def _collapse_ws(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = HSPACE_RE.sub(" ", text)
    text = SPACE_AROUND_NL_RE.sub("\n", text)
    return text.strip(" \n")


def normalize_franco(text: str) -> str:
    """NFKC, drop zero-width chars, lowercase, collapse whitespace.

    Digits and repeated letters are kept as-is.
    """
    text = unicodedata.normalize("NFKC", text)
    text = ZERO_WIDTH_RE.sub("", text)
    text = text.lower()
    return _collapse_ws(text)


def normalize_egyptian(text: str, strip_tashkeel: bool = True) -> str:
    """Drop zero-width chars, strip tatweel, optionally strip tashkeel, collapse
    whitespace. Nothing else (no alef / ta-marbuta / punctuation changes)."""
    text = ZERO_WIDTH_RE.sub("", text)
    text = text.replace(TATWEEL, "")
    if strip_tashkeel:
        text = TASHKEEL_RE.sub("", text)
    return _collapse_ws(text)


# ---------------------------------------------------------------------------
# Foreign scripts and emoji
# ---------------------------------------------------------------------------
# Character classes returned by `char_class`:
#   "ok"      keep
#   "symbol"  emoji / pictographs / variation selectors / other symbols:
#             removed from both sides unconditionally
#   "foreign" a letter from a script other than Latin or Arabic (CJK, Cyrillic,
#             Greek, Hebrew, ...): removed from both sides only if both sides
#             contain the same foreign letters, otherwise the pair is dropped
_CLASS_CACHE: dict[str, str] = {}


def char_class(ch: str) -> str:
    c = _CLASS_CACHE.get(ch)
    if c is not None:
        return c
    cp = ord(ch)
    cat = unicodedata.category(ch)
    if cp < 0x80:
        c = "ok"
    elif (0x1F000 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF or 0xFE00 <= cp <= 0xFE0F
          or 0xE0000 <= cp <= 0xE007F or 0x2B00 <= cp <= 0x2BFF or cat in ("So", "Co", "Cs", "Cn")):
        c = "symbol"
    elif cat.startswith("L") or cat in ("Mn", "Mc"):
        name = unicodedata.name(ch, "")
        if name.startswith(("LATIN", "ARABIC", "MODIFIER LETTER")) or 0x0600 <= cp <= 0x08FF:
            c = "ok"
        elif cat in ("Mn", "Mc") and name.startswith("COMBINING"):
            c = "ok"  # generic combining marks (accents on Latin letters)
        else:
            c = "foreign"
    else:
        c = "ok"  # punctuation, digits, math symbols, separators
    _CLASS_CACHE[ch] = c
    return c


def strip_symbols_and_foreign(text: str) -> tuple[str, str, bool]:
    """Remove symbol and foreign-script chars.

    Returns (cleaned_text, removed_foreign_letters, removed_any_symbol).
    Whitespace is re-collapsed after removal.
    """
    kept, foreign = [], []
    removed_symbol = False
    for ch in text:
        k = char_class(ch)
        if k == "ok":
            kept.append(ch)
        elif k == "symbol":
            removed_symbol = True
        else:
            foreign.append(ch)
    if not foreign and not removed_symbol:
        return text, "", False
    return _collapse_ws("".join(kept)), "".join(foreign), removed_symbol
