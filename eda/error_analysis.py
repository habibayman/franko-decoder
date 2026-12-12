"""
Stratified Error Analysis for Franco -> Egyptian Arabic predictions.

Computes across ALL dev documents:
  1. Strict CER/WER/EM + sensitivity checks (folding Eastern digits & hamza/yaa/taa)
  2. Line-level CER distribution (exact matches vs. error buckets)
  3. Top character & word substitutions
  4. Stratified sample of N error lines saved to CSV (with word_diffs + empty
     manual_label column) for quick human inspection and final report tables.

Usage:
  .venv/bin/python eda/error_analysis.py \
      --gold data/v2_pure/dev_docs.jsonl \
      --pred outputs/og_transV2_rope_swiglu_17.8M_char_pure/dev_preds_beam4.jsonl \
      --out-dir outputs/og_transV2_rope_swiglu_17.8M_char_pure \
      --sample-size 100 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import compute_metrics
from src.preprocessing import normalize_eastern_digits, strip_tashkeel_and_tatweel

ORTH_FOLD = str.maketrans("أإآىة", "ااايه")


def fold_orth(s: str) -> str:
    return normalize_eastern_digits(s).translate(ORTH_FOLD)


def word_diffs(ref: str, pred: str, max_items: int = 8) -> str:
    rw, pw = ref.split(), pred.split()
    diffs = []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(rw, pw):
        if tag != "equal":
            diffs.append(f"[{' '.join(rw[i1:i2])} -> {' '.join(pw[j1:j2])}]")
    return "; ".join(diffs[:max_items])


def main() -> None:
    ap = argparse.ArgumentParser(description="Full & stratified error analysis on dev predictions")
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--sample-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    refs, srcs, preds = {}, {}, {}
    with open(args.gold, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            did = str(r["ID"])
            refs[did] = strip_tashkeel_and_tatweel(r["Egyptian"])
            srcs[did] = r["Franco"]

    with open(args.pred, encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            preds[str(r["ID"])] = strip_tashkeel_and_tatweel(r["prediction"])

    common = [i for i in refs if i in preds]
    p_list = [preds[i] for i in common]
    r_list = [refs[i] for i in common]

    m_raw = compute_metrics(p_list, r_list)
    m_dig = compute_metrics([normalize_eastern_digits(x) for x in p_list], [normalize_eastern_digits(x) for x in r_list])
    m_fld = compute_metrics([fold_orth(x) for x in p_list], [fold_orth(x) for x in r_list])

    # Line-level bucketing across all aligned docs
    cer_buckets: dict[str, list[dict]] = {
        "exact_0%": [],
        "0_to_2%": [],
        "2_to_5%": [],
        "5_to_10%": [],
        "10_to_20%": [],
        "20%+": [],
    }
    bucket_edits = Counter()
    bucket_chars = Counter()
    word_subs = Counter()
    total_lines = 0

    for did in common:
        sl = [x.strip() for x in srcs[did].replace("\r", "").split("\n") if x.strip()]
        rl = [x.strip() for x in refs[did].replace("\r", "").split("\n") if x.strip()]
        pl = [x.strip() for x in preds[did].replace("\r", "").split("\n") if x.strip()]
        if not (len(sl) == len(rl) == len(pl)):
            continue
        for s, r, p in zip(sl, rl, pl):
            if not r:
                continue
            total_lines += 1
            d = Levenshtein.distance(p, r)
            cer = d / len(r)
            if d == 0:
                b = "exact_0%"
            elif cer <= 0.02:
                b = "0_to_2%"
            elif cer <= 0.05:
                b = "2_to_5%"
            elif cer <= 0.10:
                b = "5_to_10%"
            elif cer <= 0.20:
                b = "10_to_20%"
            else:
                b = "20%+"
            bucket_edits[b] += d
            bucket_chars[b] += len(r)
            if d > 0:
                cer_buckets[b].append(
                    {
                        "bucket": b,
                        "doc_id": did,
                        "cer_pct": round(cer * 100, 2),
                        "edits": d,
                        "ref_len": len(r),
                        "src": s,
                        "ref": r,
                        "pred": p,
                    }
                )
                rw, pw = r.split(), p.split()
                for tag, i1, i2, j1, j2 in Levenshtein.opcodes(rw, pw):
                    if tag == "replace" and (i2 - i1) == (j2 - j1):
                        for a, bw in zip(rw[i1:i2], pw[j1:j2]):
                            word_subs[(a, bw)] += 1
            else:
                cer_buckets[b].append({"bucket": b})

    # Stratified sample from the 5 non-zero error buckets
    rng = random.Random(args.seed)
    err_keys = ["0_to_2%", "2_to_5%", "5_to_10%", "10_to_20%", "20%+"]
    per_bucket = max(1, args.sample_size // len(err_keys))
    sampled: list[dict] = []
    for k in err_keys:
        pool = cer_buckets[k]
        take = min(per_bucket, len(pool))
        chosen = rng.sample(pool, take)
        for item in chosen:
            item["word_diffs"] = word_diffs(item["ref"], item["pred"])
            item["manual_label"] = ""
            sampled.append(item)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"error_sample_{len(sampled)}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["bucket", "doc_id", "cer_pct", "edits", "ref_len", "word_diffs", "src", "ref", "pred", "manual_label"],
        )
        w.writeheader()
        w.writerows(sampled)

    tot_ed = sum(bucket_edits.values())
    dist_summary = {
        b: {
            "lines": len(cer_buckets[b]),
            "pct_lines": round(len(cer_buckets[b]) / max(1, total_lines) * 100, 2),
            "edits": bucket_edits[b],
            "pct_of_all_edits": round(bucket_edits[b] / max(1, tot_ed) * 100, 2),
        }
        for b in cer_buckets
    }

    summary = {
        "n_docs": len(common),
        "aligned_lines": total_lines,
        "metrics_strict": {k: round(v * 100, 4) for k, v in m_raw.items() if k in ("cer", "macro_cer", "wer", "exact_match")},
        "metrics_digits_folded": {k: round(v * 100, 4) for k, v in m_dig.items() if k in ("cer", "wer")},
        "metrics_orth_folded": {k: round(v * 100, 4) for k, v in m_fld.items() if k in ("cer", "wer")},
        "line_cer_distribution": dist_summary,
        "top_25_word_subs": [{"ref": a, "pred": b, "count": c} for (a, b), c in word_subs.most_common(25)],
        "sample_csv": str(csv_path),
    }
    json_path = args.out_dir / "error_analysis_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== FULL ERROR DISTRIBUTION ({total_lines:,} aligned lines across {len(common):,} docs) ===")
    for b, d in dist_summary.items():
        print(f"  {b:<10}: {d['lines']:>6,} lines ({d['pct_lines']:5.2f}%) | {d['edits']:>7,} edits ({d['pct_of_all_edits']:5.2f}% of all edits)")
    print(f"\nSaved stratified {len(sampled)}-line sample -> {csv_path}")
    print(f"Saved summary JSON -> {json_path}")


if __name__ == "__main__":
    main()
