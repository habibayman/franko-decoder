"""Data sanitization and normalization module for Franco-Arabic to Egyptian Arabic transliteration.

Key rules implemented based on project specifications and TA guidelines:
1. Input (Franco):
   - Whitelist filter: strictly Latin letters (a-z, A-Z), Arabizi digits (0-9),
     standard whitespace and common punctuation.
   - Strips non-Latin characters: foreign scripts (Chinese, Korean, Cyrillic, etc.),
     emojis, and accidental Arabic text leaked into the Franco side.
   - Preserves all Arabizi numerals (2, 3, 5, 7, etc.).
   - Preserves repeated characters (e.g. 'yaaaaa', 'kbeeer', 'noor') to maintain
     vowel length, shaddah, and emotional elongation.
   - Normalizes unicode (NFKC) and standardizes punctuation (e.g. Arabic commas/question marks).

2. Output (Egyptian Arabic):
   - Preserves all Hamza forms (أ, إ, آ, ء, ئ, ؤ) as required by ground truth.
   - Preserves repeated characters (e.g. ياااا, ووو) matching the target conventions.
   - Strips typographical tatweel / kashida (ـ).
   - Strips non-Arabic foreign scripts: Chinese, Japanese, Korean, Cyrillic, Latin letters, emojis, and symbols.
   - Preserves or optionally normalizes diacritics / tashkeel (default: preserve).

3. Dataset Quality Filtering:
   - Identifies corrupted pairs where Franco lost a large fraction of its content
     (e.g., scraped rows that were primarily Chinese or Arabic).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import re
import unicodedata
from typing import Any

import pandas as pd
from pyarabic import araby

logger = logging.getLogger(__name__)

# Arabizi punctuation mapping
PUNCTUATION_MAPPING = str.maketrans({
    "؟": "?",
    "،": ",",
    "؛": ";",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "«": '"',
    "»": '"',
})

# Accented / French / academic transliteration Latin characters supported by team vocab
TEAM_ACCENTED_LATIN = "āéīöṭḥüáʾṣḍʿūóšñèíǧäàōẓøçôġåúḫïḵčṯḏßëãîæēłʔḳćńýžˈâðşəɡăêđıśɣḡżþęĀÉĪÖṬḤÜÁʾṢḌʿŪÓŠÑÈÍǦÄÀŌẒØÇÔĠÅÚḪÏḴČṮḎSSËÃÎÆĒŁʔḲĆŃÝŽˈÂÐŞƏꞬĂÊĐIŚƔḠŻÞĘ"

# Typographic symbols supported by team vocab
TEAM_TYPOGRAPHIC_SYMBOLS = "’•—”“–×·»′→±‘∠§↑⁄›«÷√†−£⋅⇒≥←≤¨¶≈€】↓∞【≠¢¿…²½¹³¼¾″‑∙∫"

# Whitelist regex for Franco: keeps Latin letters, Arabizi digits, whitespace,
# punctuation, team accented letters, and typographic symbols.
FRANCO_WHITELIST_PATTERN = re.compile(
    r"[^a-zA-Z0-9\s\.,!\?;:\'\"\-_\(\)\[\]\{\}/\\@#%&*+=~^<>|`"
    + re.escape(TEAM_ACCENTED_LATIN)
    + re.escape(TEAM_TYPOGRAPHIC_SYMBOLS)
    + r"]+"
)

# Whitelist regex for Arabic: strictly aligned with team vocabulary (173 tokens).
# Keeps: Arabic letters, Hamzas, loan letters (ڤ چ پ گ ژ ڨ), Persian/Urdu variants (ک ی ھ),
# presentation forms (ﻻ ﻟ ﺎ ﻴ ﭬ ﭭ), religious marks (ﷺ ٱ), digits, punctuation, and typographic symbols.
ARABIC_WHITELIST_PATTERN = re.compile(
    r"[^"
    r"\u0621-\u063a"       # Hamzas and basic Arabic letters: ء to غ
    r"\u0640"              # Tatweel (ـ) - kept in whitelist, handled by strip_tatweel
    r"\u0641-\u064a"       # Letters: ف to ي
    r"\u064b-\u0652"       # Tashkeel / diacritics
    r"\u0670"              # Dagger alif (ٰ)
    r"\u067e\u0686\u06a4\u06af\u0698\u06a8"  # Loan letters: پ, چ, ڤ, گ, ژ, ڨ
    r"\u06a9\u06cc\u06be"  # Persian/Urdu variants: ک, ی, ھ
    r"\ufefb\ufedf\ufe8e\ufef2\ufb6c\ufb6d"  # Presentation forms: ﻻ, ﻟ, ﺎ, ﻴ, ﭬ, ﭭ
    r"\ufdfa\u0671\u06d6\u06d7\u06da\u06e1"  # Religious marks: ﷺ, ٱ, small Quranic signs
    r"0-9"                 # Western digits
    r"\u0660-\u0669"       # Arabic-Indic digits ٠-٩
    r"\u066b\u066c"        # Arabic decimal (٫) and thousands (٬) separators
    r"\s"                  # Whitespace
    r"\.,!\?;:\'\"\-_\(\)\[\]\{\}/\\@#%&*+=~^<>|$`"  # Standard punctuation & symbols
    r"؟،؛٪"                # Standard Arabic punctuation
    r"ˈØÅ"                 # Rare Latin letters preserved in team target
    + re.escape(TEAM_TYPOGRAPHIC_SYMBOLS)
    + r"]+"
)

# URLs
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")

# Invisible zero-width and directional formatting characters
ZERO_WIDTH_PATTERN = re.compile(r"[\u200b-\u200f\ufeff\u202a-\u202e\u061c]")

# Empty leftover brackets after foreign text removal: (), [], {}
EMPTY_BRACKETS_PATTERN = re.compile(r"\(\s*\)|\[\s*\]|\{\s*\}")

# Repeated horizontal whitespace (spaces, tabs)
MULTIPLE_SPACES_PATTERN = re.compile(r"[ \t]+")

# Excessive newlines (> 2 consecutive newlines)
EXCESSIVE_NEWLINES_PATTERN = re.compile(r"\n{3,}")


def clean_franco(text: Any, strip_urls: bool = False) -> str:
    """Sanitizes Franco-Arabic input text according to project constraints.

    Args:
        text: Raw Franco input string (or NaN/other type).
        strip_urls: Whether to strip web URLs. Default False to preserve full text.

    Returns:
        Cleaned Franco string containing only Latin letters, Arabizi digits,
        and standard punctuation/whitespace.
    """
    if not isinstance(text, str) or not text:
        return ""

    # 1. Unicode normalization (NFC preserves distinct typographic presentation forms and accents)
    normalized = unicodedata.normalize("NFC", text)

    # 2. Strip invisible zero-width and directional control characters
    normalized = ZERO_WIDTH_PATTERN.sub("", normalized)

    # 3. Optional: Strip URLs
    if strip_urls:
        normalized = URL_PATTERN.sub("", normalized)

    # 4. Standardize punctuation (convert Arabic question mark/comma to ASCII)
    normalized = normalized.translate(PUNCTUATION_MAPPING)

    # 5. Remove all non-Latin, non-digit, non-standard symbols
    #    (removes Chinese, Japanese, Korean, Cyrillic, emojis, stray Arabic script)
    cleaned = FRANCO_WHITELIST_PATTERN.sub("", normalized)

    # 6. Remove empty brackets left over from stripped foreign words e.g. "()" or "[]"
    cleaned = EMPTY_BRACKETS_PATTERN.sub("", cleaned)

    # 7. Normalize horizontal whitespace and excessive newlines
    cleaned = MULTIPLE_SPACES_PATTERN.sub(" ", cleaned)
    cleaned = EXCESSIVE_NEWLINES_PATTERN.sub("\n\n", cleaned)

    # 8. Strip leading/trailing whitespace
    return cleaned.strip()


def clean_arabic(
    text: Any,
    strip_tashkeel: bool = False,
    strip_tatweel: bool = True,
    strip_urls: bool = False,
) -> str:
    """Sanitizes target Egyptian Arabic text.

    Args:
        text: Raw Egyptian Arabic target string.
        strip_tashkeel: Whether to remove Arabic diacritics/vowels. Default False
            to preserve ground-truth evaluation fidelity (e.g. tanween al-fath).
        strip_tatweel: Whether to remove typographical tatweel (kashida). Default True.
        strip_urls: Whether to strip web URLs. Default False.

    Returns:
        Cleaned Egyptian Arabic string strictly containing Arabic letters, Hamzas,
        loan letters, digits, and punctuation (foreign scripts and emojis stripped).
    """
    if not isinstance(text, str) or not text:
        return ""

    # 1. Unicode normalization (NFC preserves distinct presentation forms and ligatures)
    normalized = unicodedata.normalize("NFC", text)

    # 2. Strip invisible zero-width and directional characters
    normalized = ZERO_WIDTH_PATTERN.sub("", normalized)

    # 3. Optional: Strip URLs
    if strip_urls:
        normalized = URL_PATTERN.sub("", normalized)

    # 4. Strip typographical tatweel (ـ)
    if strip_tatweel:
        normalized = araby.strip_tatweel(normalized)

    # 5. Optional: strip diacritics/tashkeel
    if strip_tashkeel:
        normalized = araby.strip_tashkeel(normalized)

    # 6. Remove all foreign scripts, emojis, and unsupported symbols
    cleaned = ARABIC_WHITELIST_PATTERN.sub("", normalized)

    # 7. Remove empty brackets left over from stripped foreign words e.g. "()" or "[]"
    cleaned = EMPTY_BRACKETS_PATTERN.sub("", cleaned)

    # 8. Normalize whitespace
    cleaned = MULTIPLE_SPACES_PATTERN.sub(" ", cleaned)
    cleaned = EXCESSIVE_NEWLINES_PATTERN.sub("\n\n", cleaned)

    # 9. Strip leading/trailing whitespace
    return cleaned.strip()


def validate_pair(
    original_franco: str,
    cleaned_franco: str,
    cleaned_egyptian: str,
    min_franco_chars: int = 2,
    min_egyptian_chars: int = 2,
    max_stripped_ratio: float = 0.5,
    max_length_ratio: float = 8.0,
) -> tuple[bool, str]:
    """Validates if a Franco-Egyptian text pair is valid or corrupted.

    Args:
        original_franco: The raw Franco input before cleaning.
        cleaned_franco: The sanitized Franco input.
        cleaned_egyptian: The sanitized Egyptian target.
        min_franco_chars: Minimum character length required for Franco text.
        min_egyptian_chars: Minimum character length required for Egyptian text.
        max_stripped_ratio: Maximum allowed ratio of stripped characters
            ((orig_len - clean_len) / orig_len). If higher, original was mostly foreign.
        max_length_ratio: Maximum allowable length ratio between Franco and Egyptian.

    Returns:
        (is_valid, reason): Tuple of boolean validity flag and description if invalid.
    """
    if not cleaned_franco or len(cleaned_franco) < min_franco_chars:
        return False, "franco_too_short_or_empty"

    if not cleaned_egyptian or len(cleaned_egyptian) < min_egyptian_chars:
        return False, "egyptian_too_short_or_empty"

    # Only punctuation left in Franco (no letters or digits)
    if not re.search(r"[a-zA-Z0-9]", cleaned_franco):
        return False, "franco_no_alphanumeric"

    # Egyptian must contain at least one Arabic character or digit (not just punctuation)
    if not re.search(r"[\u0621-\u064a\u067e\u0686\u06a4\u06af0-9\u0660-\u0669]", cleaned_egyptian):
        return False, "egyptian_no_arabic_or_digits"

    # Check if a huge percentage of the original Franco was stripped (foreign script/Arabic)
    orig_len = max(len(original_franco), 1)
    stripped_ratio = (orig_len - len(cleaned_franco)) / orig_len
    if stripped_ratio > max_stripped_ratio:
        return False, f"franco_heavily_stripped_{stripped_ratio:.2f}"

    # Extreme length mismatch check (e.g. 5 chars vs 5000 chars)
    len_f = len(cleaned_franco)
    len_e = len(cleaned_egyptian)
    if (len_f / len_e > max_length_ratio) or (len_e / len_f > max_length_ratio):
        return False, f"length_ratio_mismatch_{len_f}:{len_e}"

    return True, "valid"


def _process_chunk(
    chunk: pd.DataFrame,
    franco_col: str,
    egyptian_col: str,
    strip_tashkeel: bool,
    strip_tatweel: bool,
    filter_invalid: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Worker function to process a chunk of the dataset."""
    cleaned_franco_list = []
    cleaned_egyptian_list = []
    valid_flags = []
    invalid_reasons = []

    has_target = egyptian_col in chunk.columns

    for _, row in chunk.iterrows():
        raw_f = str(row[franco_col]) if pd.notna(row[franco_col]) else ""
        c_f = clean_franco(raw_f)
        cleaned_franco_list.append(c_f)

        if has_target:
            raw_e = str(row[egyptian_col]) if pd.notna(row[egyptian_col]) else ""
            c_e = clean_arabic(
                raw_e,
                strip_tashkeel=strip_tashkeel,
                strip_tatweel=strip_tatweel,
            )
            cleaned_egyptian_list.append(c_e)

            is_valid, reason = validate_pair(raw_f, c_f, c_e)
            valid_flags.append(is_valid)
            if not is_valid:
                invalid_reasons.append(reason)
        else:
            valid_flags.append(len(c_f) >= 2)

    chunk = chunk.copy()
    chunk[franco_col] = cleaned_franco_list
    if has_target:
        chunk[egyptian_col] = cleaned_egyptian_list
        chunk["is_valid"] = valid_flags

    if filter_invalid and has_target:
        chunk = chunk[chunk["is_valid"]].drop(columns=["is_valid"])

    return chunk, invalid_reasons


def sanitize_dataframe(
    df: pd.DataFrame,
    franco_col: str = "Franco",
    egyptian_col: str = "Egyptian",
    strip_tashkeel: bool = False,
    strip_tatweel: bool = True,
    filter_invalid: bool = False,
    num_workers: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Sanitizes a full Franco-Arabic dataset with optional parallel processing.

    Args:
        df: Input DataFrame.
        franco_col: Column name for Franco text.
        egyptian_col: Column name for Egyptian Arabic text.
        strip_tashkeel: Whether to remove Arabic diacritics.
        strip_tatweel: Whether to remove Arabic tatweel.
        filter_invalid: If True, drops corrupted/invalid rows.
        num_workers: Number of multiprocessing workers (default: os.cpu_count()).

    Returns:
        (sanitized_df, stats_dict)
    """
    total_rows = len(df)
    if total_rows == 0:
        return df.copy(), {"total": 0, "kept": 0, "dropped": 0}

    workers = num_workers or min(os.cpu_count() or 1, 8)

    if workers <= 1 or total_rows < 5000:
        processed_df, reasons = _process_chunk(
            df,
            franco_col=franco_col,
            egyptian_col=egyptian_col,
            strip_tashkeel=strip_tashkeel,
            strip_tatweel=strip_tatweel,
            filter_invalid=filter_invalid,
        )
    else:
        chunk_size = (total_rows + workers - 1) // workers
        chunks = [df.iloc[i : i + chunk_size] for i in range(0, total_rows, chunk_size)]

        with mp.Pool(workers) as pool:
            results = pool.starmap(
                _process_chunk,
                [
                    (
                        c,
                        franco_col,
                        egyptian_col,
                        strip_tashkeel,
                        strip_tatweel,
                        filter_invalid,
                    )
                    for c in chunks
                ],
            )

        processed_df = pd.concat([res[0] for res in results], ignore_index=True)
        reasons = [r for res in results for r in res[1]]

    reason_counts: dict[str, int] = {}
    for r in reasons:
        reason_counts[r] = reason_counts.get(r, 0) + 1

    stats = {
        "total_rows": total_rows,
        "kept_rows": len(processed_df),
        "dropped_rows": total_rows - len(processed_df) if filter_invalid else 0,
        "invalid_reasons": reason_counts,
    }

    return processed_df, stats
