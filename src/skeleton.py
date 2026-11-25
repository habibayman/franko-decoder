"""Script-independent consonant skeletons for cheap alignment scoring.

Both Franco and Arabic are mapped to the same coarse consonant classes
(vowels, alef, waw and ya dropped), so a parallel pair has similar skeletons
and an unrelated pair does not. Hand-written mapping, no external data.
Used only to score/filter alignment, never as a model feature.
"""
from __future__ import annotations

import re

from rapidfuzz.distance import Indel

# Arabic letter -> class
_AR = {}
for chars, cls in (
    ("بپ", "b"), ("تطث", "t"), ("جچ", "g"), ("حه", "h"), ("خ", "x"),
    ("دض", "d"), ("ذزظ", "z"), ("ر", "r"), ("سص", "s"), ("ش", "c"),
    ("ع", "e"), ("غ", "g"), ("فڤ", "f"), ("قءأإآؤئ", "q"), ("كگ", "k"),
    ("ل", "l"), ("م", "m"), ("ن", "n"),
):
    for ch in chars:
        _AR[ch] = cls

# Franco digraphs first, then single chars
_FR_DIGRAPHS = {"sh": "c", "ch": "c", "kh": "x", "gh": "g", "th": "t", "dh": "z", "ph": "f"}
_FR = {
    "b": "b", "p": "b", "t": "t", "6": "t", "g": "g", "j": "g", "h": "h", "7": "h",
    "5": "x", "x": "x", "d": "d", "z": "z", "r": "r", "s": "s", "9": "s", "c": "k",
    "3": "e", "8": "g", "f": "f", "v": "f", "q": "q", "2": "q", "k": "k",
    "l": "l", "m": "m", "n": "n",
}
_FR_DIGRAPH_RE = re.compile("|".join(_FR_DIGRAPHS))
# digits are Franco letters only when touching a Latin letter
_STANDALONE_NUM_RE = re.compile(r"(?<![a-z])[0-9][0-9.,]*(?![a-z])")


def skeleton_franco(text: str) -> str:
    text = _STANDALONE_NUM_RE.sub(" ", text.lower())
    text = _FR_DIGRAPH_RE.sub(lambda m: _FR_DIGRAPHS[m.group(0)].upper(), text)
    out = []
    for ch in text:
        if ch.isupper():           # already-mapped digraph
            out.append(ch.lower())
        else:
            c = _FR.get(ch)
            if c:
                out.append(c)
    # collapse doubled consonants (Franco often doubles, Arabic uses shadda)
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def skeleton_arabic(text: str) -> str:
    out = [_AR[ch] for ch in text if ch in _AR]
    return re.sub(r"(.)\1+", r"\1", "".join(out))


def similarity(sk_src: str, sk_tgt: str) -> float:
    """Normalized indel similarity in [0, 1]."""
    if not sk_src and not sk_tgt:
        return 1.0
    return Indel.normalized_similarity(sk_src, sk_tgt)
