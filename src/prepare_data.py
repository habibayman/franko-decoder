"""Prepare aligned line-pair train/dev/testlike JSONL files from dataset.csv
using a deterministic document-level hash split.
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import normalize_input, normalize_target

csv.field_size_limit(2**31 - 1)

_LATIN = re.compile(r"[A-Za-z]")
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def split_of(doc_id: str) -> str:
    h = int(hashlib.md5(doc_id.encode("utf-8")).hexdigest(), 16) % 1000
    return "dev" if h < 6 else "testlike" if h < 12 else "train"


def split_lines(doc: str) -> list[str]:
    return [line.strip() for line in doc.split("\n") if line.strip()]


def is_test_format(src: str, tgt: str) -> bool:
    return bool(
        _LATIN.search(src)
        and not _ARABIC.search(src)
        and _ARABIC.search(tgt)
        and not _LATIN.search(tgt)
    )


def extract_doc_pairs(fr: str, eg: str, max_len: int, ratio_lo: float, ratio_hi: float, tf_only: bool):
    fl, el = split_lines(fr), split_lines(eg)
    if len(fl) != len(el):
        return []
    pairs = []
    for raw_a, raw_b in zip(fl, el):
        a, b = normalize_input(raw_a), normalize_target(raw_b)
        if not a or not b or len(a) > max_len:
            continue
        r = len(b) / len(a)
        if not (ratio_lo <= r <= ratio_hi):
            continue
        if tf_only and not is_test_format(a, b):
            continue
        pairs.append((a, b))
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Prepare train/dev/testlike JSONL from dataset.csv.")
    parser.add_argument("--input", required=True, help="Path to dataset.csv")
    parser.add_argument("--out", default="data", help="Output directory")
    parser.add_argument("--max-len", type=int, default=384, help="Max source chars per line pair")
    parser.add_argument("--ratio-lo", type=float, default=0.5)
    parser.add_argument("--ratio-hi", type=float, default=1.3)
    parser.add_argument("--test-format", action="store_true", help="Keep only Latin-only src / Arabic-only tgt pairs")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    handles = {k: open(os.path.join(args.out, f"{k}.jsonl"), "w", encoding="utf-8") for k in ("train", "dev", "testlike")}
    stats = collections.Counter()
    seen = set()

    with open(args.input, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            stats["docs_total"] += 1
            fr, eg = row.get("Franco") or "", row.get("Egyptian") or ""
            if not fr.strip() or not eg.strip():
                stats["docs_empty"] += 1
                continue
            key = hash((fr, eg))
            if key in seen:
                stats["docs_duplicate"] += 1
                continue
            seen.add(key)

            sp = split_of(str(row["ID"]))
            pairs = extract_doc_pairs(fr, eg, args.max_len, args.ratio_lo, args.ratio_hi, args.test_format)
            for src, tgt in pairs:
                handles[sp].write(json.dumps({"id": row["ID"], "src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
                stats[f"pairs_{sp}"] += 1
                stats[f"chars_src_{sp}"] += len(src)
            if stats["docs_total"] % 100000 == 0:
                print(f"processed {stats['docs_total']:,} docs", file=sys.stderr, flush=True)

    for fh in handles.values():
        fh.close()
    stats_path = os.path.join(args.out, "prep_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(dict(stats), f, indent=2)
    print(json.dumps(dict(stats), indent=2))


if __name__ == "__main__":
    main()
