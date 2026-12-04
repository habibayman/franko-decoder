"""
Special-Case Clustering EDA for Franco -> Egyptian Arabic dataset.

Quantifies every special case (script purity, Latin in Arabic target, Arabic in
Franco input, other scripts, URLs, and Western vs. Eastern Arabic vs. spelled-out
number clusters) at both the document level and the line level, and saves a
report-ready JSON summary.

Usage:
  .venv/bin/python eda/special_cases_eda.py \
      --csv /mnt/omar/projects/nlp_proj/dataset.csv \
      --train-lines data/train_lines.jsonl \
      --dev-docs data/dev_docs.jsonl \
      --out outputs/special_cases_eda.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

csv.field_size_limit(sys.maxsize)

AR_LETTER = re.compile(r"[\u0621-\u063A\u0641-\u064A\u0671-\u06D3]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
OTHER_SCRIPT = re.compile(
    r"[\u0400-\u04FF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF\u0370-\u03FF\u0590-\u05FF]"
)
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
WEST_NUM = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])")
EAST_NUM = re.compile(r"[\u0660-\u0669]+")
EAST_TRANS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def classify_numbers(src: str, tgt: str) -> str | None:
    """Classify how standalone Western numbers in `src` appear in `tgt`."""
    src_nums = WEST_NUM.findall(src)
    if not src_nums:
        return None
    tgt_west = set(WEST_NUM.findall(tgt))
    tgt_east = set(EAST_NUM.findall(tgt))
    has_w = has_e = has_other = False
    for num in src_nums:
        if num in tgt_west:
            has_w = True
        elif num.translate(EAST_TRANS) in tgt_east:
            has_e = True
        else:
            has_other = True
    if has_w and not has_e and not has_other:
        return "all_kept_western"
    if has_e and not has_w and not has_other:
        return "all_converted_eastern"
    if has_other and not has_w and not has_e:
        return "all_spelled_or_dropped"
    if has_w and has_e:
        return "mixed_western_and_eastern"
    if has_w and has_other:
        return "western_plus_some_spelled"
    return "eastern_plus_some_spelled"


def analyze_pair(src: str, tgt: str, stats: Counter, latin_buckets: Counter, num_clusters: Counter) -> None:
    has_ar_src = bool(AR_LETTER.search(src))
    has_lat_src = bool(LATIN_LETTER.search(src))
    has_ar_tgt = bool(AR_LETTER.search(tgt))
    has_lat_tgt = bool(LATIN_LETTER.search(tgt))
    has_other = bool(OTHER_SCRIPT.search(src) or OTHER_SCRIPT.search(tgt))
    has_url = bool(URL_RE.search(src) or URL_RE.search(tgt))

    if has_ar_src:
        stats["src_has_arabic"] += 1
    if not has_lat_src:
        stats["src_no_latin"] += 1
    if has_lat_tgt:
        stats["tgt_has_latin"] += 1
        lat_chars = len(LATIN_LETTER.findall(tgt))
        ar_chars = len(AR_LETTER.findall(tgt))
        ratio = lat_chars / max(1, lat_chars + ar_chars)
        if ratio < 0.02:
            latin_buckets["<2%_latin"] += 1
        elif ratio < 0.10:
            latin_buckets["2_to_10%_latin"] += 1
        elif ratio < 0.50:
            latin_buckets["10_to_50%_latin"] += 1
        else:
            latin_buckets[">=50%_latin"] += 1
    if not has_ar_tgt:
        stats["tgt_no_arabic"] += 1
    if has_other:
        stats["has_other_script"] += 1
    if has_url:
        stats["has_url"] += 1

    pure_script = (
        (not has_ar_src)
        and has_lat_src
        and has_ar_tgt
        and (not has_lat_tgt)
        and (not has_other)
        and (not has_url)
    )
    if pure_script:
        stats["KEPT_strict_pure_script"] += 1

    num_cls = classify_numbers(src, tgt)
    if num_cls is not None:
        stats["has_standalone_numbers"] += 1
        num_clusters[num_cls] += 1
        if pure_script and num_cls != "mixed_western_and_eastern":
            stats["KEPT_pure_script_no_mixed_nums"] += 1
        if pure_script and num_cls not in (
            "all_converted_eastern",
            "eastern_plus_some_spelled",
            "mixed_western_and_eastern",
        ):
            stats["KEPT_pure_script_no_eastern_nums"] += 1
    elif pure_script:
        stats["KEPT_pure_script_no_mixed_nums"] += 1
        stats["KEPT_pure_script_no_eastern_nums"] += 1


def format_section(total: int, stats: Counter, latin_buckets: Counter, num_clusters: Counter) -> dict:
    def pct(n: int, denom: int = total) -> float:
        return round(n / max(1, denom) * 100.0, 3)

    n_num = stats["has_standalone_numbers"]
    return {
        "total": total,
        "clusters": {k: {"count": v, "pct": pct(v)} for k, v in sorted(stats.items())},
        "removed_strict_pure_script": {
            "count": total - stats["KEPT_strict_pure_script"],
            "pct": pct(total - stats["KEPT_strict_pure_script"]),
        },
        "latin_in_target_buckets": {
            k: {"count": v, "pct_of_all": pct(v)} for k, v in latin_buckets.most_common()
        },
        "number_clusters": {
            k: {"count": v, "pct_of_numbered": pct(v, n_num), "pct_of_all": pct(v)}
            for k, v in num_clusters.most_common()
        },
    }


def scan_csv(path: Path, max_rows: int | None) -> dict:
    doc_stats, doc_lat, doc_num = Counter(), Counter(), Counter()
    total = 0
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in tqdm(reader, total=max_rows, desc=f"CSV ({path.name})"):
            if max_rows is not None and total >= max_rows:
                break
            total += 1
            analyze_pair(row.get("Franco") or "", row.get("Egyptian") or "", doc_stats, doc_lat, doc_num)
    return format_section(total, doc_stats, doc_lat, doc_num)


def scan_jsonl(path: Path, src_keys: tuple[str, ...], tgt_keys: tuple[str, ...], max_rows: int | None) -> dict:
    stats, lat, num = Counter(), Counter(), Counter()
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in tqdm(f, total=max_rows, desc=f"JSONL ({path.name})"):
            if max_rows is not None and total >= max_rows:
                break
            r = json.loads(line)
            src = next((r[k] for k in src_keys if k in r), "")
            tgt = next((r[k] for k in tgt_keys if k in r), "")
            total += 1
            analyze_pair(src, tgt, stats, lat, num)
    return format_section(total, stats, lat, num)


def print_summary(name: str, sec: dict) -> None:
    total = sec["total"]
    print(f"\n=== {name} (n={total:,}) ===")
    for k, d in sec["clusters"].items():
        print(f"  {k:<36}: {d['count']:>9,} ({d['pct']:6.2f}%)")
    rem = sec["removed_strict_pure_script"]
    print(f"  {'REMOVED_by_strict_pure_script':<36}: {rem['count']:>9,} ({rem['pct']:6.2f}%)")
    if sec["latin_in_target_buckets"]:
        print("  -- Latin in target buckets --")
        for k, d in sec["latin_in_target_buckets"].items():
            print(f"    {k:<34}: {d['count']:>9,} ({d['pct_of_all']:6.2f}%)")
    if sec["number_clusters"]:
        print("  -- Standalone number clusters --")
        for k, d in sec["number_clusters"].items():
            print(
                f"    {k:<34}: {d['count']:>9,} "
                f"({d['pct_of_numbered']:5.2f}% of numbered | {d['pct_of_all']:5.2f}% of all)"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Special-case clustering EDA")
    ap.add_argument("--csv", type=Path, default=None, help="Raw dataset.csv path")
    ap.add_argument("--train-lines", type=Path, default=None, help="Aligned train_lines.jsonl path")
    ap.add_argument("--dev-docs", type=Path, default=None, help="dev_docs.jsonl path")
    ap.add_argument("--max-rows", type=int, default=None, help="Optional cap per file for quick checks")
    ap.add_argument("--out", type=Path, default=Path("outputs/special_cases_eda.json"))
    args = ap.parse_args()

    t0 = time.time()
    report: dict[str, object] = {}

    if args.csv and args.csv.exists():
        report["raw_csv_docs"] = scan_csv(args.csv, args.max_rows)
        print_summary("RAW CSV DOCS", report["raw_csv_docs"])

    if args.train_lines and args.train_lines.exists():
        report["train_lines"] = scan_jsonl(args.train_lines, ("src", "Franco"), ("tgt", "Egyptian"), args.max_rows)
        print_summary("TRAIN LINES", report["train_lines"])

    if args.dev_docs and args.dev_docs.exists():
        report["dev_docs"] = scan_jsonl(args.dev_docs, ("Franco", "src"), ("Egyptian", "tgt"), args.max_rows)
        print_summary("DEV DOCS", report["dev_docs"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nSaved EDA report to {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
