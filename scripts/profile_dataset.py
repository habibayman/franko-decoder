"""
Stream a large Franco->Egyptian CSV once and produce:
  1. stats.json   : full-dataset statistics (lengths, ratios, script mix, truncation, duplicates)
  2. sample.csv   : a uniform random sample of rows (reservoir sampling)

Usage:
  python profile_dataset.py dataset.csv --n 5000 --seed 42

Memory stays low: rows are never all loaded at once.
"""
import argparse
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter

csv.field_size_limit(sys.maxsize)

ARABIC = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[A-Za-z]")
DIGIT = re.compile(r"[0-9]")
SCRIPT_SWITCH = re.compile(r"[A-Za-z0-9][؀-ۿ]|[؀-ۿ][A-Za-z0-9]")


def pct(values, ps=(1, 5, 25, 50, 75, 95, 99, 99.9)):
    if not values:
        return {}
    s = sorted(values)
    out = {}
    for p in ps:
        idx = min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))
        out[f"p{p}"] = s[idx]
    out["min"], out["max"] = s[0], s[-1]
    out["mean"] = round(sum(s) / len(s), 3)
    return out


def bucket(x, edges):
    for e in edges:
        if x <= e:
            return f"<={e}"
    return f">{edges[-1]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--n", type=int, default=5000, help="sample size")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--src", default="Franco")
    ap.add_argument("--tgt", default="Egyptian")
    ap.add_argument("--max-sample-chars", type=int, default=2000,
                    help="truncate long cells in sample.csv only (stats use full text)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    reservoir = []

    n_rows = 0
    n_empty_src = n_empty_tgt = 0
    src_chars, tgt_chars, src_words, tgt_words = [], [], [], []
    char_ratio, word_ratio, src_arabic_frac = [], [], []
    ends_dots_src = ends_dots_tgt = ends_dots_both = 0
    src_has_arabic = src_mostly_arabic = src_has_switch = 0
    tgt_has_latin = 0
    identical = 0
    pair_hashes, src_hashes = set(), set()
    dup_pairs = dup_src = 0
    src_charset, tgt_charset = Counter(), Counter()
    ratio_hist = Counter()

    with open(args.path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        missing = [c for c in (args.src, args.tgt) if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"Columns {missing} not found. Header is: {reader.fieldnames}")

        for row in reader:
            n_rows += 1
            s = (row.get(args.src) or "")
            t = (row.get(args.tgt) or "")
            if not s.strip():
                n_empty_src += 1
            if not t.strip():
                n_empty_tgt += 1

            ls, lt = len(s), len(t)
            ws, wt = len(s.split()), len(t.split())
            src_chars.append(ls); tgt_chars.append(lt)
            src_words.append(ws); tgt_words.append(wt)
            if ls:
                r = lt / ls
                char_ratio.append(round(r, 4))
                ratio_hist[bucket(r, [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0])] += 1
            if ws:
                word_ratio.append(round(wt / ws, 4))

            n_ar = len(ARABIC.findall(s))
            n_lat = len(LATIN.findall(s))
            frac = n_ar / max(1, n_ar + n_lat)
            src_arabic_frac.append(round(frac, 4))
            if n_ar:
                src_has_arabic += 1
            if frac > 0.8:
                src_mostly_arabic += 1
            if SCRIPT_SWITCH.search(s):
                src_has_switch += 1
            if LATIN.search(t):
                tgt_has_latin += 1
            if s.strip() == t.strip():
                identical += 1

            ds, dt = s.rstrip().endswith("..."), t.rstrip().endswith("...")
            ends_dots_src += ds; ends_dots_tgt += dt; ends_dots_both += (ds and dt)

            hp = hashlib.md5((s + "\x00" + t).encode()).digest()
            hs = hashlib.md5(s.encode()).digest()
            if hp in pair_hashes:
                dup_pairs += 1
            else:
                pair_hashes.add(hp)
            if hs in src_hashes:
                dup_src += 1
            else:
                src_hashes.add(hs)

            src_charset.update(s)
            tgt_charset.update(t)

            # reservoir sampling
            item = {k: (v[: args.max_sample_chars] if isinstance(v, str) else v) for k, v in row.items()}
            if len(reservoir) < args.n:
                reservoir.append(item)
            else:
                j = rng.randint(0, n_rows - 1)
                if j < args.n:
                    reservoir[j] = item

            if n_rows % 50000 == 0:
                print(f"...{n_rows:,} rows", file=sys.stderr)

    stats = {
        "rows": n_rows,
        "empty_src": n_empty_src,
        "empty_tgt": n_empty_tgt,
        "duplicate_pairs": dup_pairs,
        "duplicate_src_only": dup_src,
        "identical_src_tgt": identical,
        "src_contains_arabic": src_has_arabic,
        "src_mostly_arabic_gt80pct": src_mostly_arabic,
        "src_has_script_switch_inside_token": src_has_switch,
        "tgt_contains_latin": tgt_has_latin,
        "ends_with_dots": {"src": ends_dots_src, "tgt": ends_dots_tgt, "both": ends_dots_both},
        "src_chars": pct(src_chars),
        "tgt_chars": pct(tgt_chars),
        "src_words": pct(src_words),
        "tgt_words": pct(tgt_words),
        "char_ratio_tgt_over_src": pct(char_ratio),
        "char_ratio_hist": dict(sorted(ratio_hist.items())),
        "word_ratio_tgt_over_src": pct(word_ratio),
        "src_arabic_fraction": pct(src_arabic_frac),
        "src_charset_top200": src_charset.most_common(200),
        "tgt_charset_top200": tgt_charset.most_common(200),
        "src_charset_size": len(src_charset),
        "tgt_charset_size": len(tgt_charset),
    }

    with open("stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)

    with open("sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reservoir[0].keys()))
        w.writeheader()
        w.writerows(reservoir)

    print(f"Done. {n_rows:,} rows. Wrote stats.json and sample.csv ({len(reservoir)} rows).")


if __name__ == "__main__":
    main()