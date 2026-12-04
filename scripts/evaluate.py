"""
Evaluate full-document predictions against data/dev_docs.jsonl using exact
CER (primary ranking metric), WER, and Exact-Match Accuracy.

Usage:
  # Evaluate a predictions JSONL (each line: {"ID": "...", "prediction": "..."})
  uv run python scripts/evaluate.py --gold data/dev_docs.jsonl --pred outputs/preds.jsonl

  # Run a trivial identity (copy-Franco) baseline to sanity-check the harness
  uv run python scripts/evaluate.py --gold data/dev_docs.jsonl --identity-baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rapidfuzz.distance import Levenshtein
from src.metrics import compute_metrics
from src.preprocessing import strip_tashkeel_and_tatweel


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/dev_docs.jsonl")
    ap.add_argument("--pred", default=None, help="JSONL with {'ID', 'prediction'}")
    ap.add_argument("--ids-filter", default=None, help="Optional JSON list of IDs (e.g. configs/dev_fast_ids.json)")
    ap.add_argument("--identity-baseline", action="store_true",
                    help="Score raw Franco input as prediction (sanity check)")
    ap.add_argument("--keep-tashkeel", action="store_true",
                    help="Disable default tashkeel/tatweel stripping during scoring")
    ap.add_argument("--show-worst", type=int, default=3)
    args = ap.parse_args()

    gold_rows = load_jsonl(args.gold)
    if args.ids_filter:
        allowed = set(json.loads(Path(args.ids_filter).read_text(encoding="utf-8")))
        gold_rows = [r for r in gold_rows if str(r["ID"]) in allowed]

    if args.identity_baseline:
        pred_map = {str(r["ID"]): r["Franco"] for r in gold_rows}
    else:
        if not args.pred:
            sys.exit("Provide --pred <file.jsonl> or --identity-baseline")
        pred_rows = load_jsonl(args.pred)
        pred_map = {str(r["ID"]): r["prediction"] for r in pred_rows}

    preds, refs, ids = [], [], []
    missing = 0
    for r in gold_rows:
        doc_id = str(r["ID"])
        if doc_id not in pred_map:
            missing += 1
            continue
        ids.append(doc_id)
        p_txt = pred_map[doc_id]
        r_txt = r["Egyptian"]
        if not args.keep_tashkeel:
            p_txt = strip_tashkeel_and_tatweel(p_txt)
            r_txt = strip_tashkeel_and_tatweel(r_txt)
        preds.append(p_txt)
        refs.append(r_txt)

    if missing:
        sys.exit(f"Missing predictions for {missing} gold documents!")

    metrics = compute_metrics(preds, refs)
    print(json.dumps({
        "n_docs": metrics["n_docs"],
        "cer_pct": round(metrics["cer"] * 100, 4),
        "macro_cer_pct": round(metrics["macro_cer"] * 100, 4),
        "wer_pct": round(metrics["wer"] * 100, 4),
        "exact_match_pct": round(metrics["exact_match"] * 100, 4),
        "total_ref_chars": metrics["total_ref_chars"],
        "total_ref_words": metrics["total_ref_words"],
    }, indent=2))

    if args.show_worst > 0 and not args.identity_baseline:
        scored = []
        for doc_id, p, r in zip(ids, preds, refs):
            cer = Levenshtein.distance(p, r) / max(1, len(r))
            scored.append((cer, doc_id, p[:120], r[:120]))
        scored.sort(reverse=True)
        print(f"\nTop {args.show_worst} worst-CER docs:")
        for cer, doc_id, p_prev, r_prev in scored[: args.show_worst]:
            print(f"  ID={doc_id} CER={cer*100:.2f}% | PRED: {p_prev!r} | REF: {r_prev!r}")


if __name__ == "__main__":
    main()
