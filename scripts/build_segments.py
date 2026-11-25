"""Build aligned (franco, egyptian) segment pairs from the row-level splits.

Usage:
  python scripts/build_segments.py                      # train + dev, full
  python scripts/build_segments.py --limit 2000         # quick test
  python scripts/build_segments.py --splits dev --config configs/data.yaml

Writes data/processed/{split}_segments.parquet (row_id, seg_idx, franco,
egyptian, method), {split}_segments_report.json and {split}_samples.txt.
Streams the CSV; never loads the whole file.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.align import FILTERS, AlignConfig, align_row, clean_and_filter  # noqa: E402

csv.field_size_limit(sys.maxsize)

SCHEMA = pa.schema([
    ("row_id", pa.int64()),
    ("seg_idx", pa.int32()),
    ("franco", pa.string()),
    ("egyptian", pa.string()),
    ("method", pa.string()),
])

_CFG: AlignConfig | None = None


def _init_worker(cfg_dict: dict) -> None:
    global _CFG
    _CFG = AlignConfig.from_dict(cfg_dict)


def process_batch(rows: list[tuple[str, str, str]]):
    cfg = _CFG
    stats: Counter = Counter()
    row_methods: Counter = Counter()
    segs_per_row: Counter = Counter()
    records = []
    for rid, franco, egyptian in rows:
        stats["rows"] += 1
        pairs, row_method = align_row(franco, egyptian, cfg, stats)
        row_methods[row_method] += 1
        stats["segments_aligned"] += len(pairs)
        kept = 0
        for k, (s, t, m) in enumerate(pairs):
            stats[f"aligned_method_{m}"] += 1
            res = clean_and_filter(s, t, cfg, stats)
            if res is None:
                continue
            records.append((int(rid), k, res[0], res[1], m))
            kept += 1
        segs_per_row[kept] += 1
        if kept == 0:
            stats["rows_with_no_kept_segment"] += 1
    return records, stats, row_methods, segs_per_row


def read_batches(path: Path, batch_size: int, limit: int | None):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[:3] == ["ID", "Franco", "Egyptian"], header
        batch, n = [], 0
        for row in reader:
            if limit is not None and n >= limit:
                break
            batch.append((row[0], row[1], row[2]))
            n += 1
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def hist(values: Counter, width: int, max_edge: int) -> dict[str, int]:
    out: Counter = Counter()
    for v, c in values.items():
        b = min(v // width * width, max_edge)
        out[f"{b}-{b + width - 1}" if b < max_edge else f">={max_edge}"] += c
    keyf = lambda k: int(k.split("-")[0].lstrip(">="))  # noqa: E731
    return {k: out[k] for k in sorted(out, key=keyf)}


def print_hist(title: str, h: dict[str, int]) -> None:
    total = sum(h.values()) or 1
    print(f"\n{title}")
    peak = max(h.values()) if h else 1
    for k, v in h.items():
        print(f"  {k:>9} {v:>10,} {100 * v / total:5.1f}% {'#' * int(40 * v / peak)}")


def run_split(split: str, cfg_all: dict, args) -> None:
    cfg = AlignConfig.from_dict(cfg_all)
    src_path = ROOT / cfg_all[f"raw_{split}"]
    out_dir = ROOT / cfg_all["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    out_path = out_dir / f"{split}_segments{suffix}.parquet"
    tmp_path = out_path.with_suffix(".parquet.tmp")

    rng = random.Random(args.seed)
    res_all, res_dp = [], []        # reservoir samples
    seen_all = seen_dp = 0
    stats, row_methods, segs_per_row = Counter(), Counter(), Counter()
    src_len, tgt_len, ratio_h, seg_method = Counter(), Counter(), Counter(), Counter()

    writer = pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd")
    buf: list = []

    def flush():
        if buf:
            cols = list(zip(*buf))
            writer.write_table(pa.Table.from_arrays([pa.array(c) for c in cols], schema=SCHEMA))
            buf.clear()

    t0 = time.time()
    n_workers = args.workers or max(1, min(16, (os.cpu_count() or 2) - 2))
    print(f"[{split}] {src_path} -> {out_path} with {n_workers} workers")
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(cfg.__dict__,)) as pool:
        for records, st, rm, spr in pool.imap(process_batch, read_batches(src_path, args.batch_rows, args.limit),
                                               chunksize=1):
            stats.update(st)
            row_methods.update(rm)
            segs_per_row.update(spr)
            for r in records:
                _, _, s, t, m = r
                src_len[len(s)] += 1
                tgt_len[len(t)] += 1
                ratio_h[round(len(t) / len(s), 1)] += 1
                seg_method[m] += 1
                seen_all += 1
                if len(res_all) < args.n_samples:
                    res_all.append(r)
                elif (k := rng.randrange(seen_all)) < args.n_samples:
                    res_all[k] = r
                if m.startswith("dp"):
                    seen_dp += 1
                    if len(res_dp) < args.n_dp_samples:
                        res_dp.append(r)
                    elif (k := rng.randrange(seen_dp)) < args.n_dp_samples:
                        res_dp[k] = r
            buf.extend(records)
            if len(buf) >= 200_000:
                flush()
            if stats["rows"] % 20_000 < args.batch_rows:
                el = time.time() - t0
                print(f"  rows {stats['rows']:>8,}  segs {seen_all:>9,}  {stats['rows'] / el:,.0f} rows/s", flush=True)
    flush()
    writer.close()
    tmp_path.replace(out_path)
    elapsed = time.time() - t0

    rows = stats["rows"]
    aligned = stats["segments_aligned"]
    filter_keys = list(FILTERS)
    report = {
        "split": split,
        "config": cfg.__dict__,
        "rows": rows,
        "elapsed_sec": round(elapsed, 1),
        "segments_aligned": aligned,
        "segments_kept": stats["kept"],
        "kept_share_of_aligned": round(stats["kept"] / max(aligned, 1), 4),
        "row_method_share": {k: round(v / rows, 4) for k, v in row_methods.most_common()},
        "row_method_counts": dict(row_methods),
        "kept_segment_method_counts": dict(seg_method.most_common()),
        "filter_drops_share_of_aligned (first filter that fired)": {
            k: round(stats[k] / max(aligned, 1), 4) for k in filter_keys},
        "filter_drop_counts": {k: stats[k] for k in filter_keys},
        "other_counters": {k: v for k, v in sorted(stats.items())
                           if k not in filter_keys and k not in ("rows", "kept", "segments_aligned")},
        "kept_segments_per_row": hist(segs_per_row, 5, 60),
        "kept_segments_per_row_mean": round(stats["kept"] / max(rows, 1), 2),
        "franco_len_hist": hist(src_len, 32, 288),
        "egyptian_len_hist": hist(tgt_len, 32, 288),
        "ratio_hist": {str(k): ratio_h[k] for k in sorted(ratio_h)},
    }
    (out_dir / f"{split}_segments_report{suffix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))

    print(f"\n[{split}] done in {elapsed:,.0f}s: {rows:,} rows -> {aligned:,} aligned -> {stats['kept']:,} kept "
          f"({report['kept_segments_per_row_mean']} kept segs/row)")
    print("row method share:", report["row_method_share"])
    print("drops (share of aligned):", report["filter_drops_share_of_aligned (first filter that fired)"])
    print("other:", report["other_counters"])
    print_hist("kept segments per row", report["kept_segments_per_row"])
    print_hist("franco segment length (chars)", report["franco_len_hist"])
    print_hist("egyptian segment length (chars)", report["egyptian_len_hist"])

    with open(out_dir / f"{split}_samples{suffix}.txt", "w", encoding="utf-8") as f:
        for title, res in ((f"{len(res_all)} RANDOM PAIRS", res_all), (f"{len(res_dp)} DP PAIRS", res_dp)):
            f.write(f"===== {title} =====\n\n")
            for rid, k, s, t, m in res:
                f.write(f"[row {rid} seg {k} {m}] ratio={len(t) / len(s):.2f}\n  F: {s}\n  E: {t}\n\n")
    print(f"\nsamples -> {out_dir / f'{split}_samples{suffix}.txt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows per split")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--batch-rows", type=int, default=200)
    ap.add_argument("--n-samples", type=int, default=30)
    ap.add_argument("--n-dp-samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    cfg_all = yaml.safe_load((ROOT / args.config).read_text())
    for split in args.splits:
        run_split(split, cfg_all, args)


if __name__ == "__main__":
    main()
