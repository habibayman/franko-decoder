import argparse
import csv
import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import BidirEnsemble, PureMBREnsemble

# allow csv rows with long multi-paragraph documents
csv.field_size_limit(2**31 - 1)


def main():
    parser = argparse.ArgumentParser(description="Transliterate Egyptian Arabizi to Arabic.")
    parser.add_argument("--l2r", nargs="+", required=True, help="One or more L2R TransformerV2 checkpoints (e.g. 78M 46M)")
    parser.add_argument("--r2l", nargs="*", default=[], help="Zero or more R2L TransformerV2 checkpoints (e.g. 78M 46M)")
    # Optional legacy 18M GBDT reranker mode
    parser.add_argument("--ctc", help="Legacy CTC checkpoint (enables BidirEnsemble GBDT mode)")
    parser.add_argument("--lm", help="Legacy bigram LM path (for BidirEnsemble GBDT mode)")
    parser.add_argument("--reranker", help="Legacy GBDT reranker path (for BidirEnsemble GBDT mode)")
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=340)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--allow-latin", action="store_true")
    parser.add_argument("--no-length-guard", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--keep-loaded", action="store_true", help="Keep all models in VRAM simultaneously")
    parser.add_argument("--device", choices=["cuda", "cpu"], default=None)
    parser.add_argument("--text")
    parser.add_argument("--input")
    parser.add_argument("--output", default="submission.csv")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else None
    if args.reranker:
        if not (args.ctc and args.lm and len(args.l2r) == 1 and len(args.r2l) == 1):
            parser.error("Legacy GBDT mode requires 1 --l2r, 1 --r2l, --ctc, --lm, and --reranker")
        ens = BidirEnsemble(
            l2r_path=args.l2r[0],
            r2l_path=args.r2l[0],
            ctc_path=args.ctc,
            lm_path=args.lm,
            reranker_path=args.reranker,
            beam=args.beam,
            arabic_only=not args.allow_latin,
            device=device,
        )
    else:
        ens = PureMBREnsemble(
            l2r_paths=args.l2r,
            r2l_paths=args.r2l,
            beam=args.beam,
            arabic_only=not args.allow_latin,
            length_guard=not args.no_length_guard,
            max_tokens=args.max_tokens,
            use_bf16=args.bf16,
            low_vram=not args.keep_loaded,
            device=device,
        )

    if args.text is not None:
        print(ens([args.text], max_len=args.max_len)[0])
        return

    if not args.input:
        parser.error("Provide either --text or --input")

    with open(args.input, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    preds = ens([r["Franco"] for r in rows], max_len=args.max_len)
    with open(args.output, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Egyptian"])
        for r, p in zip(rows, preds):
            writer.writerow([r["ID"], p])
    guard_msg = f" | length_guard_fired={ens.guard_fired}" if hasattr(ens, "guard_fired") else ""
    print(f"Wrote {len(preds)} rows to {args.output} in {time.time() - t0:.1f}s{guard_msg}")


if __name__ == "__main__":
    main()
