"""
Generate n-best bidirectional candidates (L2R beam=5 + R2L beam=4) and teacher-forced
2-judge cross-scores across all dev documents, caching to JSONL for fast offline GBDT
ablation and training on CPU.

Usage:
  .venv/bin/python scripts/build_reranker_candidates.py \
      --l2r-ckpt outputs/og_transV2_rope_swiglu_42.8M_char_pure_tashkeel/best.pt \
      --r2l-ckpt outputs/og_transV2_rope_swiglu_17.8M_char_pure_tashkeel_r2l/best.pt \
      --tokenizer outputs/og_transV2_rope_swiglu_42.8M_char_pure_tashkeel/char_vocab.json \
      --dev-file data/v2_pure/dev_docs.jsonl \
      --out outputs/bidir_reranker/candidates_l2r5_r2l4.jsonl \
      --l2r-beam 5 --r2l-beam 4 --max-chunk-chars 400 --fp16
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import pad_batch
from src.models import build_model
from src.preprocessing import split_doc_into_chunks, split_doc_preserving_layout
from src.reranker import decode_pred_ids, score_candidates_seq2seq
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID, BaseTokenizer, load_tokenizer


def _load_model(ckpt_path: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    model = build_model(meta["model"], meta["size"], vocab_size=meta["vocab_size"], pad_id=PAD_ID).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, meta


@torch.no_grad()
def _generate_nbest(
    model: torch.nn.Module,
    tokenizer: BaseTokenizer,
    chunks: list[str],
    device: torch.device,
    *,
    beam_size: int,
    length_penalty: float,
    batch_lines: int,
    max_seq_len: int,
    reverse_target: bool,
    fp16: bool,
    desc: str,
) -> list[list[str]]:
    encoded = [tokenizer.encode(ln, add_bos=False, add_eos=True)[:max_seq_len] for ln in chunks]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    results: list[list[str]] = [[] for _ in chunks]
    use_amp = fp16 and device.type == "cuda"

    for pos in tqdm(range(0, len(order), batch_lines), desc=desc):
        idx_chunk = order[pos : pos + batch_lines]
        src_ids = pad_batch([encoded[i] for i in idx_chunk], PAD_ID).to(device)
        max_new = min(max_seq_len, int(src_ids.size(1) * 1.4) + 16)
        with torch.amp.autocast("cuda", enabled=use_amp):
            nbest_batch = model.beam_decode(
                src_ids,
                bos_id=BOS_ID,
                eos_id=EOS_ID,
                beam_size=beam_size,
                max_new_tokens=max_new,
                length_penalty=length_penalty,
                return_nbest=True,
            )
        for orig_i, hyps in zip(idx_chunk, nbest_batch):
            results[orig_i] = [decode_pred_ids(tokenizer, ids, reverse_target=reverse_target) for _, ids in hyps]

    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2r-ckpt", required=True)
    ap.add_argument("--r2l-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--dev-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--l2r-beam", type=int, default=5)
    ap.add_argument("--r2l-beam", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--batch-lines", type=int, default=64)
    ap.add_argument("--score-max-tokens", type=int, default=16384)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--max-chunk-chars", type=int, default=400)
    ap.add_argument("--max-docs", type=int, default=None, help="Cap docs for quick smoke tests")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer(args.tokenizer)

    docs: list[dict] = []
    with open(args.dev_file, encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                docs.append(json.loads(ln))
                if args.max_docs is not None and len(docs) >= args.max_docs:
                    break

    all_chunks: list[str] = []
    chunk_meta: list[dict] = []
    for doc in docs:
        doc_id = str(doc["ID"])
        chunks, layout = split_doc_into_chunks(doc["Franco"], max_chunk_chars=args.max_chunk_chars)
        tgt_lines, _ = split_doc_preserving_layout(doc["Egyptian"])
        non_empty_lines = [entry for entry in layout if entry[0]]
        lines_match = len(non_empty_lines) == len(tgt_lines)

        c_pos = 0
        line_idx = 0
        for is_non_empty, _, seps in layout:
            if not is_non_empty:
                continue
            n_pieces = len(seps)
            aligned_ref = tgt_lines[line_idx] if (lines_match and n_pieces == 1) else None
            for p_i in range(n_pieces):
                all_chunks.append(chunks[c_pos])
                chunk_meta.append({
                    "doc_id": doc_id,
                    "chunk_idx": c_pos,
                    "is_aligned_line": aligned_ref is not None,
                    "ref": aligned_ref,
                })
                c_pos += 1
            line_idx += 1

    print(
        f"Loaded {len(docs):,} docs -> {len(all_chunks):,} chunks "
        f"({sum(1 for m in chunk_meta if m['is_aligned_line']):,} exact-aligned <= {args.max_chunk_chars}c lines) "
        f"| device={device}",
        flush=True,
    )

    # 1. L2R candidate generation
    t1 = time.time()
    l2r_model, l2r_meta = _load_model(args.l2r_ckpt, device)
    l2r_rev = bool(l2r_meta.get("reverse_target", False))
    l2r_nbest = _generate_nbest(
        l2r_model, tokenizer, all_chunks, device,
        beam_size=args.l2r_beam, length_penalty=args.length_penalty,
        batch_lines=args.batch_lines, max_seq_len=args.max_seq_len,
        reverse_target=l2r_rev, fp16=args.fp16, desc=f"L2R beam={args.l2r_beam}",
    )
    print(f"L2R beam={args.l2r_beam} done in {time.time() - t1:.1f}s", flush=True)
    del l2r_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. R2L candidate generation
    t2 = time.time()
    r2l_model, r2l_meta = _load_model(args.r2l_ckpt, device)
    r2l_rev = bool(r2l_meta.get("reverse_target", True))
    r2l_nbest = _generate_nbest(
        r2l_model, tokenizer, all_chunks, device,
        beam_size=args.r2l_beam, length_penalty=args.length_penalty,
        batch_lines=args.batch_lines, max_seq_len=args.max_seq_len,
        reverse_target=r2l_rev, fp16=args.fp16, desc=f"R2L beam={args.r2l_beam}",
    )
    print(f"R2L beam={args.r2l_beam} done in {time.time() - t2:.1f}s", flush=True)

    # 3. Deduplicate candidate pools per chunk
    rows: list[dict] = []
    flat_srcs: list[str] = []
    flat_cands: list[str] = []
    cand_counts: list[int] = []

    for src, meta_i, z_hyps, r_hyps in zip(all_chunks, chunk_meta, l2r_nbest, r2l_nbest):
        pool: dict[str, list[int]] = {}
        for rank, txt in enumerate(z_hyps):
            if txt not in pool:
                pool[txt] = [rank, -1]
            elif pool[txt][0] == -1:
                pool[txt][0] = rank
        for rank, txt in enumerate(r_hyps):
            if txt not in pool:
                pool[txt] = [-1, rank]
            elif pool[txt][1] == -1:
                pool[txt][1] = rank

        cands = list(pool.keys())
        l2r_ranks = [pool[c][0] for c in cands]
        r2l_ranks = [pool[c][1] for c in cands]
        rows.append({
            **meta_i,
            "src": src,
            "cands": cands,
            "l2r_rank": l2r_ranks,
            "r2l_rank": r2l_ranks,
        })
        flat_srcs.extend([src] * len(cands))
        flat_cands.extend(cands)
        cand_counts.append(len(cands))

    print(
        f"Total deduplicated candidates: {len(flat_cands):,} "
        f"(avg {len(flat_cands)/max(1, len(rows)):.2f}/chunk)",
        flush=True,
    )

    # 4. Teacher-forcing cross-scoring: R2L is already on GPU!
    t3 = time.time()
    r2l_flat = score_candidates_seq2seq(
        r2l_model, tokenizer, flat_srcs, flat_cands, device,
        reverse_target=r2l_rev, max_seq_len=args.max_seq_len,
        max_tokens=args.score_max_tokens, fp16=args.fp16,
    )
    print(f"R2L cross-scoring done in {time.time() - t3:.1f}s", flush=True)
    del r2l_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    t4 = time.time()
    l2r_model, _ = _load_model(args.l2r_ckpt, device)
    l2r_flat = score_candidates_seq2seq(
        l2r_model, tokenizer, flat_srcs, flat_cands, device,
        reverse_target=l2r_rev, max_seq_len=args.max_seq_len,
        max_tokens=args.score_max_tokens, fp16=args.fp16,
    )
    print(f"L2R cross-scoring done in {time.time() - t4:.1f}s", flush=True)
    del l2r_model

    # 5. Attach scores and write JSONL
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pos = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row, n_c in zip(rows, cand_counts):
            row["l2r"] = [round(v, 6) for v in l2r_flat[pos : pos + n_c]]
            row["r2l"] = [round(v, 6) for v in r2l_flat[pos : pos + n_c]]
            pos += n_c
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(rows):,} candidate rows to {out_path} in {time.time() - t0:.1f}s total.", flush=True)


if __name__ == "__main__":
    main()
