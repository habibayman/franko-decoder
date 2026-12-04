"""
Shared input preprocessing, layout-preserving line splitting, and line-level
quality filters used identically across splitting, training, eval, and inference.

Design rules:
  - Input-only normalization (preprocess_src_line):
      * Unicode NFC
      * Strip \r, BOM (\ufeff), and zero-width chars (\u200b-\u200d)
      * Unify Arabic punctuation on input: ، -> ,  ؟ -> ?  ؛ -> ;
      * Unify curly apostrophes: ’ / ‘ -> '  (keep curly double quotes “ / ”)
      * Collapse horizontal spaces/tabs and strip outer whitespace
      * Preserve casing (crucial for copying English acronyms/proper nouns)
      * Preserve all digits (Arabizi numerals + real numbers)
  - Target (Egyptian): NEVER normalized.
"""
from __future__ import annotations

import re
import unicodedata

AR_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u067E\u0686\u0698\u06A4\u06AF]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
OTHER_SCRIPT_RE = re.compile(
    r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0370-\u03FF\u0590-\u05FF]"
)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
ZERO_WIDTH_RE = re.compile(r"[\r\ufeff\u200b\u200c\u200d]")
HORIZ_SPACE_RE = re.compile(r"[ \t]+")
# Tashkeel (fathatan..sukun, extended marks, superscript alef) + tatweel.
# Deliberately preserves U+0653-U+0655 (madda / hamza above / hamza below).
TASHKEEL_RE = re.compile(r"[\u064B-\u0652\u0656-\u065E\u0670]")
TATWEEL = "\u0640"
EAST_TO_WEST_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

SRC_PUNCT_TRANS = str.maketrans({
    "،": ",",
    "؟": "?",
    "؛": ";",
    "’": "'",
    "‘": "'",
})


def preprocess_src_line(line: str) -> str:
    """Apply minimal, safe normalization to a single Franco input line."""
    line = unicodedata.normalize("NFC", line)
    line = ZERO_WIDTH_RE.sub("", line)
    line = line.translate(SRC_PUNCT_TRANS)
    line = HORIZ_SPACE_RE.sub(" ", line).strip()
    return line


def strip_tashkeel_and_tatweel(text: str) -> str:
    """Remove Arabic diacritics (tashkeel) and tatweel while keeping hamzas/taa marbuta."""
    text = text.replace(TATWEEL, "")
    return TASHKEEL_RE.sub("", text)


def clean_tgt_line(line: str) -> str:
    """Strip CR, outer whitespace, tashkeel, and tatweel on target lines (no hamza/ة changes)."""
    return strip_tashkeel_and_tatweel(line.replace("\r", "")).strip()


def split_doc_preserving_layout(text: str) -> tuple[list[str], list[tuple[bool, str]]]:
    """
    Split a raw document on '\\n' while recording blank/whitespace-only lines so
    predictions can be rejoined with the exact original newline layout.

    Returns:
        non_empty_lines: list of non-empty lines (preprocessed with preprocess_src_line)
        layout: list of (is_non_empty, original_blank_line) entries
    """
    raw_lines = text.replace("\r", "").split("\n")
    non_empty: list[str] = []
    layout: list[tuple[bool, str]] = []
    for raw in raw_lines:
        if raw.strip():
            non_empty.append(preprocess_src_line(raw))
            layout.append((True, ""))
        else:
            layout.append((False, raw))
    return non_empty, layout


def rejoin_doc_preserving_layout(pred_lines: list[str], layout: list[tuple[bool, str]]) -> str:
    """Reconstruct a full document from per-line predictions and saved layout."""
    out: list[str] = []
    it = iter(pred_lines)
    for is_non_empty, blank in layout:
        if is_non_empty:
            out.append(next(it))
        else:
            out.append(blank)
    return "\n".join(out)


def has_arabic_letter(text: str) -> bool:
    return bool(AR_LETTER_RE.search(text))


def has_latin_letter(text: str) -> bool:
    return bool(LATIN_LETTER_RE.search(text))


def has_other_script(text: str) -> bool:
    return bool(OTHER_SCRIPT_RE.search(text))


def has_url(text: str) -> bool:
    return bool(URL_RE.search(text))


def normalize_eastern_digits(text: str) -> str:
    """Convert Eastern Arabic-Indic digits (٠-٩) to Western ASCII digits (0-9)."""
    return text.translate(EAST_TO_WEST_DIGITS)


def chunk_long_line(line: str, max_chars: int = 250) -> tuple[list[str], list[str]]:
    """
    Losslessly split a long line into chunks <= max_chars at natural boundaries
    (sentence end -> clause -> space -> hard cut), returning (chunks, separators)
    such that "".join(c + s for c, s in zip(chunks, separators)) == line.
    """
    if max_chars <= 0 or len(line) <= max_chars:
        return [line], [""]

    chunks: list[str] = []
    seps: list[str] = []
    n = len(line)
    start = 0
    while start < n:
        if n - start <= max_chars:
            chunks.append(line[start:])
            seps.append("")
            break

        hi = start + max_chars
        lo = start + max(1, max_chars // 2)
        cut = -1
        sep = ""

        # Priority 1: sentence boundaries (keep punctuation on left chunk)
        for delim in (". ", "? ", "! "):
            idx = line.rfind(delim, lo, hi)
            if idx != -1 and idx + 1 > cut:
                cut = idx + 1
                sep = " "

        # Priority 2: clause boundaries
        if cut == -1:
            for delim in (", ", "; ", ": "):
                idx = line.rfind(delim, lo, hi)
                if idx != -1 and idx + 1 > cut:
                    cut = idx + 1
                    sep = " "

        # Priority 3: word boundary (space)
        if cut == -1:
            idx = line.rfind(" ", lo, hi)
            if idx == -1:
                idx = line.rfind(" ", start + 1, hi)
            if idx != -1:
                cut = idx
                sep = " "

        # Priority 4: hard cut if unbroken token
        if cut == -1:
            cut = hi
            sep = ""

        chunks.append(line[start:cut])
        seps.append(sep)
        start = cut + len(sep)

    return chunks, seps


def split_doc_into_chunks(
    text: str, max_chunk_chars: int = 250
) -> tuple[list[str], list[tuple[bool, str, list[str]]]]:
    """
    Split a raw document on '\\n' and losslessly chunk long lines (> max_chunk_chars)
    so neither newline layout nor intra-line punctuation/spacing is lost.
    """
    raw_lines = text.replace("\r", "").split("\n")
    all_chunks: list[str] = []
    layout: list[tuple[bool, str, list[str]]] = []
    for raw in raw_lines:
        if raw.strip():
            ln = preprocess_src_line(raw)
            chunks, seps = chunk_long_line(ln, max_chars=max_chunk_chars)
            all_chunks.extend(chunks)
            layout.append((True, "", seps))
        else:
            layout.append((False, raw, []))
    return all_chunks, layout


def rejoin_doc_from_chunks(
    pred_chunks: list[str], layout: list[tuple[bool, str, list[str]]]
) -> str:
    """Reconstruct a full document from per-chunk predictions and saved chunk layout."""
    out: list[str] = []
    it = iter(pred_chunks)
    for is_non_empty, blank, seps in layout:
        if is_non_empty:
            pieces = [next(it) for _ in seps]
            out.append("".join(p + s for p, s in zip(pieces, seps)))
        else:
            out.append(blank)
    return "\n".join(out)


def arabic_letter_fraction(text: str) -> float:
    n_ar = len(AR_LETTER_RE.findall(text))
    if n_ar == 0:
        return 0.0
    n_lat = len(LATIN_LETTER_RE.findall(text))
    return n_ar / max(1, n_ar + n_lat)


def line_passes_filters(src_line: str, tgt_line: str, strict_pure: bool = False) -> tuple[bool, str]:
    """
    Validate a single aligned (src_line, tgt_line) pair using our data-driven rules:
      - Both non-empty
      - 0 Arabic letters in Franco src_line
      - If strict_pure=True (literal Franco->Arabic rule):
          * src_line must contain Latin letters
          * tgt_line must contain 0 Latin letters and >=1 Arabic letter
          * Neither side may contain other scripts (Cyrillic/CJK/Greek/Hebrew) or URLs
      - Char ratio len(tgt)/len(src):
          * len(src) >= 50: [0.70, 1.05]  (empirical p1..~p99)
          * len(src) <  50: [0.55, 1.25]  (small-number variance allowance)
      - Word ratio len(tgt.split())/len(src.split()):
          * words(src) >= 10: [0.65, 1.25]
    """
    if not src_line or not tgt_line:
        return False, "empty_line"
    if has_arabic_letter(src_line):
        return False, "ar_letter"

    if strict_pure:
        if not has_latin_letter(src_line):
            return False, "no_latin_src"
        if has_latin_letter(tgt_line):
            return False, "latin_in_tgt"
        if not has_arabic_letter(tgt_line):
            return False, "no_ar_tgt"
        if has_other_script(src_line) or has_other_script(tgt_line):
            return False, "other_script"
        if has_url(src_line) or has_url(tgt_line):
            return False, "url"

    ls, lt = len(src_line), len(tgt_line)
    char_ratio = lt / ls
    if ls >= 50:
        if not (0.70 <= char_ratio <= 1.05):
            return False, "char_ratio_long"
    else:
        if not (0.55 <= char_ratio <= 1.25):
            return False, "char_ratio_short"

    ws = len(src_line.split())
    if ws >= 10:
        wt = len(tgt_line.split())
        word_ratio = wt / ws
        if not (0.65 <= word_ratio <= 1.25):
            return False, "word_ratio"

    return True, "ok"
