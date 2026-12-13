"""
End-to-end bidirectional ensemble decoder (L2R + R2L + GBDT reranker) for dev or hidden test CSV.

Usage:
  .venv/bin/python scripts/decode_ensemble.py \
      --l2r-ckpt outputs/og_transV2_rope_swiglu_42.8M_char_pure_tashkeel/best.pt \
      --r2l-ckpt outputs/og_transV2_rope_swiglu_17.8M_char_pure_tashkeel_r2l/best.pt \
      --tokenizer outputs/og_transV2_rope_swiglu_42.8M_char_pure_tashkeel/char_vocab.json \
      --reranker outputs/bidir_reranker/reranker_l2r_r2l.pkl \
      --input test.csv --out submission.csv --fp16
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import pickle
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_reranker_candidates import _generate_nbest, _load_model
from scripts.decode import load_inputs
from src.preprocessing import rejoin_doc_from_chunks, split_doc_into_chunks
from src.reranker import predict_reranked_chunks, score_candidates_ctc, score_candidates_seq2seq
from src.tokenizers import load_tokenizer

csv.field_size_limit(sys.maxsize)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2r-ckpt", required=True)
    ap.add_argument("--r2l-ckpt", required=True)
    ap.add_argument("--ctc-ckpt", default=None, help="Optional BiLSTM-CTC checkpoint for 3-judge reranking")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--reranker", required=True, help="Path to reranker_l2r_r2l.pkl")
    ap.add_argument("--input", required=True, help="Input JSONL or test CSV")
    ap.add_argument("--out", required=True, help="Output JSONL or submission CSV")
    ap.add_argument("--l2r-beam", type=int, default=None, help="Override saved l2r_beam")
    ap.add_argument("--r2l-beam", type=int, default=None, help="Override saved r2l_beam")
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--batch-lines", type=int, default=64)
    ap.add_argument("--score-max-tokens", type=int, default=16384)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--max-chunk-chars", type=int, default=None, help="Override saved max_chunk_chars")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer)
    with open(args.reranker, "rb") as f:
        rr = pickle.load(f)

    gbdt = rr["model"]
    l2r_beam = args.l2r_beam if args.l2r_beam is not None else int(rr["l2r_beam"])
    r2l_beam = args.r2l_beam if args.r2l_beam is not None else int(rr["r2l_beam"])
    max_chunk_chars = args.max_chunk_chars if args.max_chunk_chars is not None else int(rr.get("max_chunk_chars", 400))

    docs = load_inputs(args.input)
    all_chunks: list[str] = []
    doc_layouts: list[tuple[int, int, list]] = []
    for doc in docs:
        chunks, layout = split_doc_into_chunks(doc["Franco"], max_chunk_chars=max_chunk_chars)
        start = len(all_chunks)
        all_chunks.extend(chunks)
        doc_layouts.append((start, len(all_chunks), layout))

    print(
        f"Ensemble decoding {len(docs):,} docs ({len(all_chunks):,} chunks) | "
        f"l2r_beam={l2r_beam}, r2l_beam={r2l_beam} | device={device}",
        flush=True,
    )

    l2r_model, l2r_meta = _load_model(args.l2r_ckpt, device)
    l2r_rev = bool(l2r_meta.get("reverse_target", False))
    l2r_nbest = _generate_nbest(
        l2r_model, tokenizer, all_chunks, device,
        beam_size=l2r_beam, length_penalty=args.length_penalty,
        batch_lines=args.batch_lines, max_seq_len=args.max_seq_len,
        reverse_target=l2r_rev, fp16=args.fp16, desc=f"L2R beam={l2r_beam}",
    )
    del l2r_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    r2l_model, r2l_meta = _load_model(args.r2l_ckpt, device)
    r2l_rev = bool(r2l_meta.get("reverse_target", True))
    r2l_nbest = _generate_nbest(
        r2l_model, tokenizer, all_chunks, device,
        beam_size=r2l_beam, length_penalty=args.length_penalty,
        batch_lines=args.batch_lines, max_seq_len=args.max_seq_len,
        reverse_target=r2l_rev, fp16=args.fp16, desc=f"R2L beam={r2l_beam}",
    )

    ctc_preds: list[str] | None = None
    if args.ctc_ckpt:
        ctc_model, _ = _load_model(args.ctc_ckpt, device)
        ctc_nbest = _generate_nbest(
            ctc_model, tokenizer, all_chunks, device,
            beam_size=1, length_penalty=args.length_penalty,
            batch_lines=args.batch_lines, max_seq_len=args.max_seq_len,
            reverse_target=False, fp16=args.fp16, desc="CTC greedy",
        )
        ctc_preds = [hyps[0] for hyps in ctc_nbest]
    else:
        ctc_model = None

    rows: list[dict] = []
    flat_srcs: list[str] = []
    flat_cands: list[str] = []
    cand_counts: list[int] = []
    for idx_i, (src, z_hyps, r_hyps) in enumerate(zip(all_chunks, l2r_nbest, r2l_nbest)):
        pool: dict[str, list[int]] = {}
        for rank, txt in enumerate(z_hyps):
            if txt not in pool:
                pool[txt] = [rank, -1, 0]
        for rank, txt in enumerate(r_hyps):
            if txt not in pool:
                pool[txt] = [-1, rank, 0]
            elif pool[txt][1] == -1:
                pool[txt][1] = rank
        if ctc_preds is not None:
            c_txt = ctc_preds[idx_i]
            if c_txt not in pool:
                pool[c_txt] = [-1, -1, 1]
            else:
                pool[c_txt][2] = 1
        cands = list(pool.keys())
        row_d = {
            "src": src,
            "cands": cands,
            "l2r_rank": [pool[c][0] for c in cands],
            "r2l_rank": [pool[c][1] for c in cands],
        }
        if ctc_preds is not None:
            row_d["is_ctc"] = [pool[c][2] for c in cands]
        rows.append(row_d)
        flat_srcs.extend([src] * len(cands))
        flat_cands.extend(cands)
        cand_counts.append(len(cands))

    if ctc_model is not None:
        ctc_scores = score_candidates_ctc(
            ctc_model, tokenizer, all_chunks, [r["cands"] for r in rows], device,
            max_seq_len=args.max_seq_len, batch_lines=args.batch_lines, fp16=args.fp16,
        )
        for row_d, sc in zip(rows, ctc_scores):
            row_d["ctc"] = sc
        del ctc_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    r2l_flat = score_candidates_seq2seq(
        r2l_model, tokenizer, flat_srcs, flat_cands, device,
        reverse_target=r2l_rev, max_seq_len=args.max_seq_len,
        max_tokens=args.score_max_tokens, fp16=args.fp16,
    )
    del r2l_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    l2r_model, _ = _load_model(args.l2r_ckpt, device)
    l2r_flat = score_candidates_seq2seq(
        l2r_model, tokenizer, flat_srcs, flat_cands, device,
        reverse_target=l2r_rev, max_seq_len=args.max_seq_len,
        max_tokens=args.score_max_tokens, fp16=args.fp16,
    )
    del l2r_model

    pos = 0
    for row, n_c in zip(rows, cand_counts):
        row["l2r"] = l2r_flat[pos : pos + n_c]
        row["r2l"] = r2l_flat[pos : pos + n_c]
        pos += n_c

    best_chunks = predict_reranked_chunks(gbdt, rows, l2r_beam=l2r_beam, r2l_beam=r2l_beam)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ID", "Egyptian"])
            for doc, (s, e, layout) in zip(docs, doc_layouts):
                w.writerow([doc["ID"], rejoin_doc_from_chunks(best_chunks[s:e], layout)])
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            for doc, (s, e, layout) in zip(docs, doc_layouts):
                pred_doc = rejoin_doc_from_chunks(best_chunks[s:e], layout)
                f.write(json.dumps({"ID": str(doc["ID"]), "prediction": pred_doc}, ensure_ascii=False) + "\n")

    print(f"Done in {time.time() - t0:.1f}s. Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
