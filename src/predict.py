import argparse
import csv
import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import BidirEnsemble

# allow csv rows with long multi-paragraph documents
csv.field_size_limit(2**31 - 1)


def main():
    parser = argparse.ArgumentParser(description="Transliterate Egyptian Arabizi to Arabic.")
    parser.add_argument("--l2r", required=True)
    parser.add_argument("--r2l", required=True)
    parser.add_argument("--ctc", required=True)
    parser.add_argument("--lm", required=True)
    parser.add_argument("--reranker", required=True)
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--allow-latin", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--text")
    parser.add_argument("--input")
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    ens = BidirEnsemble(
        l2r_path=args.l2r,
        r2l_path=args.r2l,
        ctc_path=args.ctc,
        lm_path=args.lm,
        reranker_path=args.reranker,
        beam=args.beam,
        arabic_only=not args.allow_latin,
        device=device,
    )

    if args.text is not None:
        print(ens([args.text])[0])
        return

    if not args.input:
        parser.error("Provide either --text or --input")

    with open(args.input, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    preds = ens([r["Franco"] for r in rows])
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Egyptian"])
        for r, p in zip(rows, preds):
            writer.writerow([r["ID"], p])
    print(f"Wrote {len(preds)} rows to {args.output} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
