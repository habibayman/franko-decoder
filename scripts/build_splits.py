"""
Build leak-free document-level train/dev splits and clean aligned training lines
from the full 542,947-row dataset.csv using streaming (low RAM).

Outputs:
  - configs/dev_ids.json       : ordered list of held-out dev document IDs (git-trackable)
  - configs/dev_fast_ids.json  : stratified fast-eval subset of dev IDs (git-trackable)
  - data/dev_docs.jsonl        : raw, untouched dev documents {"ID", "Franco", "Egyptian"}
  - data/train_lines.jsonl     : clean aligned training lines {"doc_id", "src", "tgt"}
  - data/split_summary.json    : full accounting of drops, overlap audit, and stats

Usage:
  uv run python scripts/build_splits.py ../dataset.csv --dev-docs 3000 --dev-fast 500 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

# Allow running from repo root without installing package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import (
    arabic_letter_fraction,
    clean_tgt_line,
    has_arabic_letter,
    line_passes_filters,
    normalize_eastern_digits,
    preprocess_src_line,
)

csv.field_size_limit(sys.maxsize)


def stratified_sample_ids(items: list[tuple[str, int]], k: int, rng: random.Random, n_bins: int = 4) -> list[str]:
    """Stratify (doc_id, src_len) items into length quartiles and sample k IDs evenly."""
    if k > len(items):
        raise ValueError(f"Requested {k} dev docs, but only {len(items)} spotless docs available")
    ordered = sorted(items, key=lambda x: (x[1], x[0]))
    n = len(ordered)
    base, rem = divmod(k, n_bins)
    chosen: list[str] = []
    for b in range(n_bins):
        lo = (b * n) // n_bins
        hi = ((b + 1) * n) // n_bins
        bucket = [doc_id for doc_id, _ in ordered[lo:hi]]
        rng.shuffle(bucket)
        take = base + (1 if b < rem else 0)
        chosen.extend(bucket[:take])
    return sorted(chosen, key=lambda x: int(x) if x.isdigit() else x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_csv", help="Path to dataset.csv")
    ap.add_argument("--dev-docs", type=int, default=3000)
    ap.add_argument("--dev-fast", type=int, default=500)
    ap.add_argument("--dev-ids-file", default=None,
                    help="Reuse an existing configs/dev_ids.json for exact split parity (e.g. on Kaggle)")
    ap.add_argument("--dev-fast-ids-file", default=None,
                    help="Reuse an existing configs/dev_fast_ids.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--long-overlap-chars", type=int, default=40,
                    help="Drop train lines matching a dev line only if len(src) >= this threshold")
    ap.add_argument("--configs-dir", default="configs")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--strict-pure", action="store_true",
                    help="Enforce literal pure Franco input -> pure Arabic output (drop pairs with Latin in tgt, URLs, or other scripts)")
    ap.add_argument("--normalize-train-digits", action="store_true",
                    help="Normalize Eastern Arabic digits (٠-٩ -> 0-9) in training targets only (dev untouched)")
    ap.add_argument("--keep-tashkeel", action="store_true",
                    help="Preserve Arabic tashkeel/diacritics on target lines instead of stripping them")
    args = ap.parse_args()

    configs_dir = Path(args.configs_dir)
    data_dir = Path(args.data_dir)
    configs_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # PASS 1: Deduplicate, filter unusable docs, catalog spotless docs
    # ------------------------------------------------------------------
    print("Pass 1/2: Scanning dataset.csv for deduplication and dev-eligible docs...", file=sys.stderr)
    seen_src_hashes: set[bytes] = set()
    kept_doc_ids: set[str] = set()
    spotless_docs: list[tuple[str, int]] = []
    doc_stats = Counter()

    with open(args.dataset_csv, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            doc_stats["total_rows"] += 1
            doc_id = str(row["ID"]).strip()
            src = row.get("Franco") or ""
            tgt = row.get("Egyptian") or ""

            if not src.strip() or not tgt.strip():
                doc_stats["dropped_empty"] += 1
                continue

            h = hashlib.md5(src.strip().encode("utf-8")).digest()
            if h in seen_src_hashes:
                doc_stats["dropped_duplicate_src"] += 1
                continue
            seen_src_hashes.add(h)

            if arabic_letter_fraction(src) > 0.50:
                doc_stats["dropped_mostly_arabic"] += 1
                continue

            src_lines = [preprocess_src_line(x) for x in src.replace("\r", "").split("\n") if x.strip()]
            tgt_fn = (lambda s: s.replace("\r", "").strip()) if args.keep_tashkeel else clean_tgt_line
            tgt_lines = [tgt_fn(x) for x in tgt.replace("\r", "").split("\n") if x.strip()]
            if not src_lines or len(src_lines) != len(tgt_lines):
                doc_stats["dropped_nl_mismatch"] += 1
                continue

            kept_doc_ids.add(doc_id)
            doc_stats["kept_matched_docs"] += 1

            # Spotless check for dev eligibility: 0 Arabic letters + every line passes filters
            if not has_arabic_letter(src):
                all_ok = all(
                    line_passes_filters(sl, tl, strict_pure=args.strict_pure)[0]
                    for sl, tl in zip(src_lines, tgt_lines)
                )
                if all_ok:
                    spotless_docs.append((doc_id, len(src)))
                    doc_stats["spotless_dev_eligible"] += 1

            if doc_stats["total_rows"] % 100000 == 0:
                print(f"  Pass 1: {doc_stats['total_rows']:,} rows...", file=sys.stderr)

    del seen_src_hashes  # free memory

    if args.dev_ids_file and Path(args.dev_ids_file).exists():
        dev_ids_list = [str(x) for x in json.loads(Path(args.dev_ids_file).read_text(encoding="utf-8"))]
        dev_id_set = set(dev_ids_list)
        if args.dev_fast_ids_file and Path(args.dev_fast_ids_file).exists():
            dev_fast_ids_list = [str(x) for x in json.loads(Path(args.dev_fast_ids_file).read_text(encoding="utf-8"))]
        else:
            dev_fast_ids_list = dev_ids_list[: args.dev_fast]
        print(f"  Reusing {len(dev_ids_list):,} dev IDs from {args.dev_ids_file}.", file=sys.stderr)
    else:
        rng = random.Random(args.seed)
        dev_ids_list = stratified_sample_ids(spotless_docs, args.dev_docs, rng, n_bins=4)
        dev_id_set = set(dev_ids_list)

        # Stratified fast-eval subset from dev_docs
        dev_len_map = {doc_id: length for doc_id, length in spotless_docs if doc_id in dev_id_set}
        dev_items = [(doc_id, dev_len_map[doc_id]) for doc_id in dev_ids_list]
        dev_fast_ids_list = stratified_sample_ids(dev_items, args.dev_fast, random.Random(args.seed + 1), n_bins=4)

        (configs_dir / "dev_ids.json").write_text(json.dumps(dev_ids_list, indent=2), encoding="utf-8")
        (configs_dir / "dev_fast_ids.json").write_text(json.dumps(dev_fast_ids_list, indent=2), encoding="utf-8")
        print(f"  Selected {len(dev_ids_list):,} dev docs ({len(dev_fast_ids_list):,} fast-dev) "
              f"from {len(spotless_docs):,} spotless docs.", file=sys.stderr)

    # ------------------------------------------------------------------
    # PASS 2: Write raw dev_docs.jsonl + temporary train lines, then audit overlaps
    # ------------------------------------------------------------------
    print("Pass 2/2: Exporting dev_docs.jsonl and candidate train lines...", file=sys.stderr)
    dev_docs_path = data_dir / "dev_docs.jsonl"
    train_tmp_path = data_dir / "train_lines.tmp.jsonl"
    train_final_path = data_dir / "train_lines.jsonl"

    dev_line_set: set[str] = set()
    dev_doc_ids_written: set[str] = set()
    train_doc_ids_seen: set[str] = set()
    line_filter_reasons = Counter()

    with (
        open(args.dataset_csv, newline="", encoding="utf-8-sig", errors="replace") as fin,
        open(dev_docs_path, "w", encoding="utf-8") as fdev,
        open(train_tmp_path, "w", encoding="utf-8") as ftmp,
    ):
        reader = csv.DictReader(fin)
        n_seen = 0
        for row in reader:
            n_seen += 1
            doc_id = str(row["ID"]).strip()
            if doc_id not in kept_doc_ids:
                continue

            src = row.get("Franco") or ""
            tgt = row.get("Egyptian") or ""

            if doc_id in dev_id_set:
                # Save 100% raw untouched document for dev evaluation
                fdev.write(json.dumps({"ID": doc_id, "Franco": src, "Egyptian": tgt}, ensure_ascii=False) + "\n")
                dev_doc_ids_written.add(doc_id)
                for raw_l in src.replace("\r", "").split("\n"):
                    if raw_l.strip():
                        dev_line_set.add(preprocess_src_line(raw_l))
            else:
                train_doc_ids_seen.add(doc_id)
                src_lines = [preprocess_src_line(x) for x in src.replace("\r", "").split("\n") if x.strip()]
                tgt_fn = (lambda s: s.replace("\r", "").strip()) if args.keep_tashkeel else clean_tgt_line
                tgt_lines = [tgt_fn(x) for x in tgt.replace("\r", "").split("\n") if x.strip()]
                for sl, tl in zip(src_lines, tgt_lines):
                    ok, reason = line_passes_filters(sl, tl, strict_pure=args.strict_pure)
                    line_filter_reasons[reason] += 1
                    if ok:
                        if args.normalize_train_digits:
                            tl = normalize_eastern_digits(tl)
                        ftmp.write(json.dumps({"doc_id": doc_id, "src": sl, "tgt": tl}, ensure_ascii=False) + "\n")

            if n_seen % 100000 == 0:
                print(f"  Pass 2: {n_seen:,} rows...", file=sys.stderr)

    # Assert zero document-level overlap
    doc_overlap = dev_doc_ids_written & train_doc_ids_seen
    assert not doc_overlap, f"Document leakage detected: {len(doc_overlap)} overlapping IDs!"
    assert len(dev_doc_ids_written) == len(dev_id_set), (
        f"Expected {len(dev_id_set)} dev docs written, got {len(dev_doc_ids_written)}"
    )

    # ------------------------------------------------------------------
    # Overlap audit + drop ONLY long (>= long_overlap_chars) exact overlaps
    # ------------------------------------------------------------------
    print("Auditing train<->dev line overlaps and writing final train_lines.jsonl...", file=sys.stderr)
    short_overlap_counter: Counter[str] = Counter()
    long_overlap_counter: Counter[str] = Counter()
    final_train_lines = 0
    dropped_long_overlaps = 0
    kept_short_overlaps = 0

    with (
        open(train_tmp_path, encoding="utf-8") as fin,
        open(train_final_path, "w", encoding="utf-8") as fout,
    ):
        for raw in fin:
            rec = json.loads(raw)
            sl = rec["src"]
            if sl in dev_line_set:
                if len(sl) >= args.long_overlap_chars:
                    long_overlap_counter[sl] += 1
                    dropped_long_overlaps += 1
                    continue
                else:
                    short_overlap_counter[sl] += 1
                    kept_short_overlaps += 1
            fout.write(raw)
            final_train_lines += 1

    os.remove(train_tmp_path)

    summary = {
        "seed": args.seed,
        "dataset_csv": str(args.dataset_csv),
        "strict_pure": args.strict_pure,
        "normalize_train_digits": args.normalize_train_digits,
        "keep_tashkeel": args.keep_tashkeel,
        "doc_counts": dict(doc_stats),
        "splits": {
            "dev_docs": len(dev_doc_ids_written),
            "dev_fast_docs": len(dev_fast_ids_list),
            "dev_unique_nonempty_lines": len(dev_line_set),
            "train_docs": len(train_doc_ids_seen),
            "doc_level_overlap": len(doc_overlap),
        },
        "train_line_filtering": dict(line_filter_reasons),
        "line_overlap_audit": {
            "long_threshold_chars": args.long_overlap_chars,
            "short_overlap_occurrences_kept": kept_short_overlaps,
            "short_overlap_unique_lines": len(short_overlap_counter),
            "short_overlap_top20": short_overlap_counter.most_common(20),
            "long_overlap_occurrences_dropped": dropped_long_overlaps,
            "long_overlap_unique_lines": len(long_overlap_counter),
            "long_overlap_top20": long_overlap_counter.most_common(20),
        },
        "final_train_lines": final_train_lines,
    }

    summary_path = data_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== SPLIT SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "line_overlap_audit"}, ensure_ascii=False, indent=2))
    print("\n=== LINE OVERLAP AUDIT ===")
    print(f"Short (<{args.long_overlap_chars} chars) overlaps KEPT: "
          f"{kept_short_overlaps:,} occurrences ({len(short_overlap_counter):,} unique)")
    for text, cnt in short_overlap_counter.most_common(10):
        print(f"  [{cnt:4d}x] {text!r}")
    print(f"Long (>={args.long_overlap_chars} chars) overlaps DROPPED: "
          f"{dropped_long_overlaps:,} occurrences ({len(long_overlap_counter):,} unique)")
    for text, cnt in long_overlap_counter.most_common(10):
        print(f"  [{cnt:4d}x] {text[:120]!r}")
    print(f"\nWrote {dev_docs_path}, {train_final_path}, and {summary_path}.")


if __name__ == "__main__":
    main()
