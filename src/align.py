from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.normalize import (
    ARABIC_RE,
    LATIN_LETTER_RE,
    normalize_egyptian,
    normalize_franco,
    strip_symbols_and_foreign,
)
from src.skeleton import similarity, skeleton_arabic, skeleton_franco


@dataclass
class AlignConfig:
    max_src_len: int = 256
    target_ratio: float = 0.83          # median len(tgt) / len(src)
    ratio_min: float = 0.5
    ratio_max: float = 1.6
    strip_tashkeel: bool = True
    drop_latin_in_target: bool = True
    # skeleton similarity
    use_skeleton_sim: bool = True
    min_skeleton_sim: float = 0.6
    # an in-order pairing (lines or sentences) is trusted only if at most this
    # share of its pairs (src >= check_min_len chars) fail ratio or similarity
    pairing_max_bad_frac: float = 0.2
    check_min_len: int = 20
    # long segments
    long_split_fallback: str = "drop"   # used only when use_skeleton_sim is off
    long_split_search: int = 40         # tgt split candidates within +-N chars
    # Gale & Church DP
    dp_variance: float = 6.8
    dp_pen_11: float = 0.117            # -log P(move)
    dp_pen_21: float = 3.11
    dp_pen_10: float = 4.6
    dp_sim_weight: float = 20.0         # cost += w * (1 - sim) for matches
    dp_full_cells: int = 4000           # full DP up to n*m cells, banded above
    dp_band_min: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> "AlignConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Splitting (shared with inference)
# ---------------------------------------------------------------------------
FRANCO_SENT_RE = re.compile(r"(?<=[.!?])([\"')\]»]*)( +)")
EGY_SENT_RE = re.compile(r"(?<=[.!?؟])([\"')\]»]*)( +)")


def split_keep(text: str, pattern: re.Pattern) -> tuple[list[str], list[str]]:
    """Split `text` at `pattern` matches. Group 1 (closing quotes) stays with the
    left piece, group 2 (the whitespace) becomes the separator, so
    text == pieces[0] + seps[0] + pieces[1] + ... ."""
    pieces, seps, start = [], [], 0
    for m in pattern.finditer(text):
        pieces.append(text[start:m.start(2)])
        seps.append(m.group(2))
        start = m.end(2)
    pieces.append(text[start:])
    return pieces, seps


def split_sentences(text: str, side: str) -> list[str]:
    pat = FRANCO_SENT_RE if side == "franco" else EGY_SENT_RE
    return [p for p in split_keep(text, pat)[0] if p.strip()]


def nonempty_lines(text: str) -> list[str]:
    return [ln for ln in text.split("\n") if ln.strip()]


def _ratio(s: str, t: str) -> float:
    return len(t) / max(len(s), 1)


def pair_similarity(s: str, t: str) -> float:
    return similarity(skeleton_franco(s), skeleton_arabic(t))


# ---------------------------------------------------------------------------
# Gale & Church DP (+ optional skeleton similarity)
# ---------------------------------------------------------------------------
_SQRT2 = math.sqrt(2.0)


def _len_cost(ls: int, lt: int, c: float, s2: float) -> float:
    if ls == 0 and lt == 0:
        return 0.0
    mean = (ls + lt / c) / 2.0
    x = abs(lt - ls * c) / math.sqrt(max(mean, 1.0) * s2)
    if x < 30.0:
        return -math.log(math.erfc(x / _SQRT2))  # two-tailed P(|Z| >= x)
    return x * x / 2 + math.log(x * math.sqrt(math.pi / 2))  # asymptotic tail


def gale_church(src: list[str], tgt: list[str], cfg: AlignConfig) -> list[tuple[list[int], list[int]]]:
    """Best alignment as a list of (src_idx_list, tgt_idx_list)."""
    n, m = len(src), len(tgt)
    ls = [len(s) for s in src]
    lt = [len(t) for t in tgt]
    use_sim = cfg.use_skeleton_sim
    if use_sim:
        sks = [skeleton_franco(s) for s in src]
        skt = [skeleton_arabic(t) for t in tgt]
    c, s2 = cfg.target_ratio, cfg.dp_variance
    moves = ((1, 1, cfg.dp_pen_11), (1, 0, cfg.dp_pen_10), (0, 1, cfg.dp_pen_10),
             (2, 1, cfg.dp_pen_21), (1, 2, cfg.dp_pen_21))
    banded = n * m > cfg.dp_full_cells
    w = max(cfg.dp_band_min, abs(n - m) + 5)
    slope = m / max(n, 1)

    INF = float("inf")
    cost = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    cost[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if (i or j) and banded and abs(j - i * slope) > w:
                continue
            best, arg = INF, None
            for di, dj, pen in moves:
                pi, pj = i - di, j - dj
                if pi < 0 or pj < 0:
                    continue
                prev = cost[pi][pj]
                if prev == INF:
                    continue
                if di == 0 or dj == 0:
                    # insertion/deletion: with similarity on, a flat penalty so
                    # that unmatched content is skipped instead of force-matched
                    step = pen if use_sim else pen + _len_cost(sum(ls[pi:i]), sum(lt[pj:j]), c, s2)
                else:
                    step = pen + _len_cost(sum(ls[pi:i]), sum(lt[pj:j]), c, s2)
                    if use_sim:
                        sim = similarity("".join(sks[pi:i]), "".join(skt[pj:j]))
                        step += cfg.dp_sim_weight * (1.0 - sim)
                total = prev + step
                if total < best:
                    best, arg = total, (di, dj)
            if i or j:
                cost[i][j], back[i][j] = best, arg
    if cost[n][m] == INF:  # band too tight; retry without band
        return gale_church(src, tgt, AlignConfig(**{**cfg.__dict__, "dp_full_cells": 10**12}))
    out = []
    i, j = n, m
    while i or j:
        di, dj = back[i][j]
        out.append((list(range(i - di, i)), list(range(j - dj, j))))
        i, j = i - di, j - dj
    out.reverse()
    return out


def pairing_ok(pairs: list[tuple[str, str]], cfg: AlignConfig) -> bool:
    """Is an in-order pairing (lines or sentences) trustworthy?"""
    checked = bad = 0
    for s, t in pairs:
        if len(s) < cfg.check_min_len:
            continue
        checked += 1
        if not (cfg.ratio_min <= _ratio(s, t) <= cfg.ratio_max):
            bad += 1
        elif cfg.use_skeleton_sim and pair_similarity(s, t) < cfg.min_skeleton_sim:
            bad += 1
    return checked == 0 or bad <= cfg.pairing_max_bad_frac * checked


def align_units(src: list[str], tgt: list[str], cfg: AlignConfig,
                stats: Counter) -> list[tuple[str, str, str]]:
    """Align two lists of sentences: in order if counts match and the pairing
    looks parallel, else DP."""
    if len(src) == len(tgt):
        if pairing_ok(list(zip(src, tgt)), cfg):
            return [(s, t, "sentences") for s, t in zip(src, tgt)]
        stats["sentence_pairing_rejected"] += 1
    pairs = []
    for si, ti in gale_church(src, tgt, cfg):
        kind = f"{len(si)}-{len(ti)}"
        stats[f"dp_move_{kind}"] += 1
        if kind in ("1-1", "1-2", "2-1"):
            pairs.append((" ".join(src[k] for k in si), " ".join(tgt[k] for k in ti), "dp"))
    return pairs


# ---------------------------------------------------------------------------
# Long-segment splitting
# ---------------------------------------------------------------------------
_SRC_PUNCT = ",;:"


def _src_split_point(s: str) -> int | None:
    """Index of the space to split `s` at: after punctuation in the middle
    third if possible, else the space closest to the middle."""
    mid = len(s) / 2
    spaces = [i for i, ch in enumerate(s) if ch == " "]
    if not spaces:
        return None
    punct = [i for i in spaces if i > 0 and s[i - 1] in _SRC_PUNCT and len(s) / 3 <= i <= 2 * len(s) / 3]
    return min(punct or spaces, key=lambda i: abs(i - mid))


def _best_split(s: str, t: str, cfg: AlignConfig) -> tuple[int, int, str] | None:
    """Return (src_space_idx, tgt_space_idx, how) or None."""
    i = _src_split_point(s)
    if i is None:
        return None
    t_spaces = [j for j, ch in enumerate(t) if ch == " "]
    if not t_spaces:
        return None
    target = i / len(s) * len(t)
    if not cfg.use_skeleton_sim:
        if cfg.long_split_fallback != "proportional":
            return None
        return i, min(t_spaces, key=lambda j: abs(j - target)), "prop"
    s1, s2 = skeleton_franco(s[:i]), skeleton_franco(s[i + 1:])
    best = None
    for j in t_spaces:
        if abs(j - target) > cfg.long_split_search:
            continue
        a = similarity(s1, skeleton_arabic(t[:j]))
        b = similarity(s2, skeleton_arabic(t[j + 1:]))
        score = min(a, b) + 0.01 * (a + b)
        if best is None or score > best[0]:
            best = (score, j, a, b)
    if best is None or min(best[2], best[3]) < cfg.min_skeleton_sim:
        return None
    return i, best[1], "sim"


def split_long(s: str, t: str, method: str, cfg: AlignConfig, stats: Counter,
               depth: int = 0) -> list[tuple[str, str, str]]:
    if len(s) <= cfg.max_src_len:
        return [(s, t, method)]
    sp = _best_split(s, t, cfg) if depth < 8 else None
    if sp is None:
        stats["long_drop_no_split"] += 1
        return []
    i, j, how = sp
    s1, s2, t1, t2 = s[:i].strip(), s[i + 1:].strip(), t[:j].strip(), t[j + 1:].strip()
    for hs, ht in ((s1, t1), (s2, t2)):
        if not hs or not ht or not (cfg.ratio_min <= _ratio(hs, ht) <= cfg.ratio_max):
            stats["long_drop_bad_half_ratio"] += 1
            return []
    stats[f"long_split_{how}"] += 1
    tag = method if method.endswith("+split") else method + "+split"
    return (split_long(s1, t1, tag, cfg, stats, depth + 1)
            + split_long(s2, t2, tag, cfg, stats, depth + 1))


# ---------------------------------------------------------------------------
# Row alignment
# ---------------------------------------------------------------------------
def align_row(franco: str, egyptian: str, cfg: AlignConfig,
              stats: Counter) -> tuple[list[tuple[str, str, str]], str]:
    """Return ([(franco_seg, egyptian_seg, method)], row_method). Segments are
    normalized but not yet cleaned/filtered. row_method is one of
    lines | lines+sentences | lines+dp | sentences | dp | empty."""
    src = normalize_franco(franco)
    tgt = normalize_egyptian(egyptian, cfg.strip_tashkeel)
    src_lines, tgt_lines = nonempty_lines(src), nonempty_lines(tgt)
    if not src_lines or not tgt_lines:
        return [], "empty"

    raw_pairs: list[tuple[str, str, str]] = []
    use_lines = len(src_lines) == len(tgt_lines)
    if use_lines and not pairing_ok(list(zip(src_lines, tgt_lines)), cfg):
        use_lines = False
        stats["line_pairing_rejected"] += 1
    if use_lines:
        for s, t in zip(src_lines, tgt_lines):
            if len(s) <= cfg.max_src_len:
                raw_pairs.append((s, t, "lines"))
                continue
            ss, ts = split_sentences(s, "franco"), split_sentences(t, "egyptian")
            if len(ss) == 1 and len(ts) == 1:
                raw_pairs.append((s, t, "lines"))
            else:
                raw_pairs.extend(align_units(ss, ts, cfg, stats))
        methods = {m for _, _, m in raw_pairs}
        row_method = "lines+dp" if "dp" in methods else "lines+sentences" if "sentences" in methods else "lines"
    else:
        ss = [x for ln in src_lines for x in split_sentences(ln, "franco")]
        ts = [x for ln in tgt_lines for x in split_sentences(ln, "egyptian")]
        raw_pairs = align_units(ss, ts, cfg, stats)
        row_method = "dp" if any(m == "dp" for _, _, m in raw_pairs) else "sentences"

    pairs = []
    for s, t, m in raw_pairs:
        pairs.extend(split_long(s, t, m, cfg, stats))
    return pairs, row_method


FILTERS = ("drop_arabic_in_franco", "drop_foreign_script_mismatch", "drop_empty",
           "drop_latin_in_target", "drop_ratio", "drop_low_similarity")


def clean_and_filter(s: str, t: str, cfg: AlignConfig, stats: Counter) -> tuple[str, str] | None:
    """Apply the pair filters in FILTERS order; count the first one that fires."""
    if ARABIC_RE.search(s):
        stats["drop_arabic_in_franco"] += 1
        return None
    s2, fs, sym_s = strip_symbols_and_foreign(s)
    t2, ft, sym_t = strip_symbols_and_foreign(t)
    if fs != ft:
        stats["drop_foreign_script_mismatch"] += 1
        return None
    if fs:
        stats["clean_foreign_removed_both"] += 1
    if sym_s or sym_t:
        stats["clean_symbols_removed"] += 1
    if not s2.strip() or not t2.strip():
        stats["drop_empty"] += 1
        return None
    if cfg.drop_latin_in_target and LATIN_LETTER_RE.search(t2):
        stats["drop_latin_in_target"] += 1
        return None
    if not (cfg.ratio_min <= _ratio(s2, t2) <= cfg.ratio_max):
        stats["drop_ratio"] += 1
        return None
    if cfg.use_skeleton_sim and pair_similarity(s2, t2) < cfg.min_skeleton_sim:
        stats["drop_low_similarity"] += 1
        return None
    stats["kept"] += 1
    return s2, t2
