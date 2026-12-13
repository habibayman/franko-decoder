"""
Augment an existing cached L2R+R2L candidates JSONL with a trained BiLSTM-CTC model:
  1) Generate 1 greedy CTC candidate per chunk (non-autoregressive, fast).
  2) If the CTC candidate is not already in `cands`, append it and score ONLY those
     newly added candidates with L2R + R2L teacher forcing.
  3) Score ALL candidates in every chunk with BiLSTM-CTC forward-backward log-likelihood.
  4) Write the augmented 3-judge candidates JSONL for `scripts/train_reranker.py`.

Usage:
  .venv/bin/python scripts/add_ctc_to_candidates.py \
      --in-candidates outputs/bidir_reranker/candidates_l2r5_r2l4.jsonl \
      --out-candidates outputs/bidir_reranker/candidates_l2r5_r2l4_ctc.jsonl \
      --ctc-ckpt outputs/og_bilstm_ctc_6.4M_char_pure_tashkeel/best.pt \
      --l2r-ckpt outputs/og_transV2_rope_swiglu_42.8M_char_pure_tashkeel/best.pt \
      --r2l-ckpt outputs/og_transV2_rope_swiglu_17.8M_char_pure_tashkeel_r2l/best.pt \
      --tokenizer outputs/og_transV2_rope_swiglu_42.8M_char_pure_tashkeel/char_vocab.json \
      --fp16
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_reranker_candidates import _generate_nbest, _load_model
from src.reranker import score_candidates_ctc, score_candidates_seq2seq
from src.tokenizers import load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-candidates", required=True)
    ap.add_argument("--out-candidates", required=True)
    ap.add_argument("--ctc-ckpt", required=True)
    ap.add_argument("--l2r-ckpt", required=True)
    ap.add_argument("--r2l-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--batch-lines", type=int, default=128)
    ap.add_argument("--score-max-tokens", type=int, default=16384)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer)

    rows: list[dict] = []
    with open(args.in_candidates, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    srcs = [r["src"] for r in rows]
    print(f"Loaded {len(rows):,} cached candidate rows | device={device}", flush=True)

    # 1. Generate greedy CTC candidates
    t1 = time.time()
    ctc_model, _ = _load_model(args.ctc_ckpt, device)
    ctc_nbest = _generate_nbest(
        ctc_model, tokenizer, srcs, device,
        beam_size=1, length_penalty=0.6,
        batch_lines=args.batch_lines, max_seq_len=args.max_seq_len,
        reverse_target=False, fp16=args.fp16, desc="CTC greedy",
    )
    ctc_preds = [hyps[0] for hyps in ctc_nbest]
    print(f"CTC greedy decode done in {time.time() - t1:.1f}s", flush=True)

    # 2. Merge CTC candidate into each row and collect ONLY newly added pairs for L2R/R2L scoring
    new_row_indices: list[int] = []
    new_srcs: list[str] = []
    new_cands: list[str] = []
    for i, (row, c_txt) in enumerate(zip(rows, ctc_preds)):
        is_ctc = [0] * len(row["cands"])
        if c_txt in row["cands"]:
            is_ctc[row["cands"].index(c_txt)] = 1
        else:
            row["cands"].append(c_txt)
            row["l2r_rank"].append(-1)
            row["r2l_rank"].append(-1)
            row["l2r"].append(0.0)
            row["r2l"].append(0.0)
            is_ctc.append(1)
            new_row_indices.append(i)
            new_srcs.append(row["src"])
            new_cands.append(c_txt)
        row["is_ctc"] = is_ctc

    print(
        f"New CTC-only candidates to score with L2R/R2L: {len(new_cands):,} / {len(rows):,} "
        f"({len(new_cands)/max(1, len(rows))*100:.1f}%)",
        flush=True,
    )

    # 3. Score ALL candidates with CTC (model already on GPU!)
    t2 = time.time()
    ctc_scores_all = score_candidates_ctc(
        ctc_model, tokenizer, srcs, [r["cands"] for r in rows], device,
        max_seq_len=args.max_seq_len, batch_lines=args.batch_lines, fp16=args.fp16,
    )
    for row, sc in zip(rows, ctc_scores_all):
        row["ctc"] = [round(v, 6) for v in sc]
    print(f"CTC forward-backward scoring done in {time.time() - t2:.1f}s", flush=True)
    del ctc_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Score ONLY new CTC-only candidates with R2L and L2R
    if new_cands:
        t3 = time.time()
        r2l_model, r2l_meta = _load_model(args.r2l_ckpt, device)
        r2l_rev = bool(r2l_meta.get("reverse_target", True))
        r2l_new = score_candidates_seq2seq(
            r2l_model, tokenizer, new_srcs, new_cands, device,
            reverse_target=r2l_rev, max_seq_len=args.max_seq_len,
            max_tokens=args.score_max_tokens, fp16=args.fp16,
        )
        for row_i, val in zip(new_row_indices, r2l_new):
            rows[row_i]["r2l"][-1] = round(val, 6)
        print(f"R2L scoring of {len(new_cands):,} CTC candidates done in {time.time() - t3:.1f}s", flush=True)
        del r2l_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        t4 = time.time()
        l2r_model, l2r_meta = _load_model(args.l2r_ckpt, device)
        l2r_rev = bool(l2r_meta.get("reverse_target", False))
        l2r_new = score_candidates_seq2seq(
            l2r_model, tokenizer, new_srcs, new_cands, device,
            reverse_target=l2r_rev, max_seq_len=args.max_seq_len,
            max_tokens=args.score_max_tokens, fp16=args.fp16,
        )
        for row_i, val in zip(new_row_indices, l2r_new):
            rows[row_i]["l2r"][-1] = round(val, 6)
        print(f"L2R scoring of {len(new_cands):,} CTC candidates done in {time.time() - t4:.1f}s", flush=True)
        del l2r_model

    out_path = Path(args.out_candidates)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows):,} 3-judge rows to {out_path} in {time.time() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
