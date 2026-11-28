"""
Stream the full Franco->Egyptian CSV once to audit:
  1. Arabic letters vs. Arabic punctuation/digits in Franco
  2. Newline (\n) alignment: exact line-count match, per-line lengths & ratios,
     number-anchor agreement, and clean-line yield
  3. Concrete spot-check examples saved to outputs/alignment_audit.json

Usage:
  python scripts/audit_alignment.py ../dataset.csv --out outputs/alignment_audit.json
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter

csv.field_size_limit(sys.maxsize)

AR_LETTER = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u067E\u0686\u0698\u06A4\u06AF]")
AR_PUNCT = re.compile(r"[،؛؟]")
AR_DIGIT = re.compile(r"[\u0660-\u0669]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
NUM_ANCHOR = re.compile(r"(?<![A-Za-z0-9])\d{2,}(?![A-Za-z0-9])")

AR_TO_WEST = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def pct(values, ps=(1, 5, 25, 50, 75, 95, 99)):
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


def ar_bucket(frac):
    if frac == 0.0:
        return "0%"
    if frac <= 0.01:
        return "(0, 1%]"
    if frac <= 0.05:
        return "(1, 5%]"
    if frac <= 0.20:
        return "(5, 20%]"
    if frac <= 0.50:
        return "(20, 50%]"
    if frac <= 0.80:
        return "(50, 80%]"
    return ">80%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--out", default="outputs/alignment_audit.json")
    ap.add_argument("--src", default="Franco")
    ap.add_argument("--tgt", default="Egyptian")
    args = ap.parse_args()

    n_rows = 0
    doc_ar_buckets = Counter()
    only_ar_punct_docs = 0
    has_ar_digit_docs = 0

    exact_nl_match = 0
    nonempty_nl_match = 0

    # Stats over nonempty-line-matched documents (excluding mostly-Arabic >50% docs)
    clean_doc_matched = 0
    total_aligned_lines = 0
    clean_aligned_lines = 0  # 0 Arabic letters in src line, ratio in [0.6, 1.2]
    lines_with_ar_letter = 0
    lines_ratio_in_band = 0
    docs_all_lines_in_band = 0

    anchor_total = 0
    anchor_hit = 0

    # Sample every k-th line length/ratio to keep memory small
    line_src_lens = []
    line_tgt_lens = []
    line_ratios = []

    examples = {
        "ar_1_to_10pct": [],
        "only_ar_punct": [],
        "nl_mismatch": [],
        "matched_bad_line_ratio": [],
    }

    with open(args.path, newline="", encoding="utf-8-sig", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            n_rows += 1
            s = row.get(args.src) or ""
            t = row.get(args.tgt) or ""

            n_ar_let = len(AR_LETTER.findall(s))
            n_lat = len(LATIN_LETTER.findall(s))
            frac = n_ar_let / max(1, n_ar_let + n_lat) if n_ar_let else 0.0
            doc_ar_buckets[ar_bucket(frac)] += 1

            has_punct = bool(AR_PUNCT.search(s))
            if n_ar_let == 0 and has_punct:
                only_ar_punct_docs += 1
                if len(examples["only_ar_punct"]) < 3:
                    examples["only_ar_punct"].append({
                        "id": row.get("ID"),
                        "src": s[:250],
                        "tgt": t[:250],
                    })
            if AR_DIGIT.search(s):
                has_ar_digit_docs += 1

            if 0.01 < frac <= 0.10 and len(examples["ar_1_to_10pct"]) < 5:
                examples["ar_1_to_10pct"].append({
                    "id": row.get("ID"),
                    "ar_frac": round(frac, 4),
                    "src": s[:350],
                    "tgt": t[:350],
                })

            s_raw = s.split("\n")
            t_raw = t.split("\n")
            if len(s_raw) == len(t_raw):
                exact_nl_match += 1

            s_ne = [x.strip() for x in s_raw if x.strip()]
            t_ne = [x.strip() for x in t_raw if x.strip()]
            if len(s_ne) == len(t_ne) and len(s_ne) > 0:
                nonempty_nl_match += 1
                if frac <= 0.50:
                    clean_doc_matched += 1
                    all_ok = True
                    for idx, (sl, tl) in enumerate(zip(s_ne, t_ne)):
                        total_aligned_lines += 1
                        ls, lt = len(sl), len(tl)
                        r = lt / max(1, ls)
                        in_band = 0.60 <= r <= 1.20
                        if in_band:
                            lines_ratio_in_band += 1
                        else:
                            all_ok = False
                            if len(examples["matched_bad_line_ratio"]) < 5 and ls >= 30:
                                examples["matched_bad_line_ratio"].append({
                                    "id": row.get("ID"),
                                    "line_idx": idx,
                                    "n_lines": len(s_ne),
                                    "ratio": round(r, 3),
                                    "src_line": sl[:220],
                                    "tgt_line": tl[:220],
                                })

                        has_ar_l = bool(AR_LETTER.search(sl))
                        if has_ar_l:
                            lines_with_ar_letter += 1
                        if in_band and not has_ar_l:
                            clean_aligned_lines += 1

                        # Subsample 1 in 20 lines for percentiles (still ~200k+ lines)
                        if total_aligned_lines % 20 == 0:
                            line_src_lens.append(ls)
                            line_tgt_lens.append(lt)
                            line_ratios.append(round(r, 4))

                        # Number anchor check on every 10th line for speed
                        if total_aligned_lines % 10 == 0:
                            nums = NUM_ANCHOR.findall(sl)
                            if nums:
                                tl_norm = tl.translate(AR_TO_WEST)
                                for num in nums:
                                    anchor_total += 1
                                    if num in tl_norm:
                                        anchor_hit += 1

                    if all_ok:
                        docs_all_lines_in_band += 1
            else:
                if frac <= 0.05 and len(examples["nl_mismatch"]) < 5 and len(s_ne) > 0:
                    examples["nl_mismatch"].append({
                        "id": row.get("ID"),
                        "src_lines": len(s_ne),
                        "tgt_lines": len(t_ne),
                        "src_preview": s[:250],
                        "tgt_preview": t[:250],
                    })

            if n_rows % 100000 == 0:
                print(f"...{n_rows:,} rows", file=sys.stderr)

    report = {
        "total_rows": n_rows,
        "src_arabic_letter_buckets": dict(doc_ar_buckets),
        "docs_with_only_ar_punct_no_letters": only_ar_punct_docs,
        "docs_with_ar_digits_in_src": has_ar_digit_docs,
        "newline_alignment": {
            "exact_nl_match_docs": exact_nl_match,
            "exact_nl_match_pct": round(exact_nl_match / max(1, n_rows) * 100, 2),
            "nonempty_nl_match_docs": nonempty_nl_match,
            "nonempty_nl_match_pct": round(nonempty_nl_match / max(1, n_rows) * 100, 2),
            "clean_doc_matched_ar_le_50pct": clean_doc_matched,
            "docs_all_lines_ratio_0.6_to_1.2": docs_all_lines_in_band,
            "docs_all_lines_in_band_pct_of_matched": round(
                docs_all_lines_in_band / max(1, clean_doc_matched) * 100, 2
            ),
            "total_aligned_lines": total_aligned_lines,
            "lines_ratio_0.6_to_1.2": lines_ratio_in_band,
            "lines_ratio_in_band_pct": round(
                lines_ratio_in_band / max(1, total_aligned_lines) * 100, 2
            ),
            "lines_with_ar_letter": lines_with_ar_letter,
            "clean_aligned_lines_no_ar_and_in_band": clean_aligned_lines,
            "number_anchor_total_checked": anchor_total,
            "number_anchor_hit_rate_pct": round(
                anchor_hit / max(1, anchor_total) * 100, 2
            ),
            "line_src_chars_pct": pct(line_src_lens),
            "line_tgt_chars_pct": pct(line_tgt_lens),
            "line_ratio_pct": pct(line_ratios),
        },
        "examples": examples,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: v for k, v in report.items() if k != "examples"}, ensure_ascii=False, indent=2))
    print(f"\nSaved full report (with examples) to {args.out}")


if __name__ == "__main__":
    main()
