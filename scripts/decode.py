"""
Standalone batched decoder for dev evaluation or hidden test set inference.
Supports greedy decoding, beam search (--beam-size 4), and checkpoint averaging.

Usage:
  .venv/bin/python scripts/decode.py \
      --ckpt outputs/transformer_base_bpe4k/best.pt \
      --input data/dev_docs.jsonl \
      --out outputs/transformer_base_bpe4k/dev_preds.jsonl \
      --beam-size 4 --fp16
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import pad_batch
from src.models import build_model
from src.preprocessing import rejoin_doc_from_chunks, split_doc_into_chunks
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID, load_tokenizer

csv.field_size_limit(sys.maxsize)


def load_averaged_state(ckpt_paths: list[str], device: torch.device) -> tuple[dict, dict]:
    first = torch.load(ckpt_paths[0], map_location=device, weights_only=False)
    meta = first["meta"]
    if len(ckpt_paths) == 1:
        return first["model_state"], meta

    avg_state = {k: v.float().clone() for k, v in first["model_state"].items()}
    for p in ckpt_paths[1:]:
        sd = torch.load(p, map_location=device, weights_only=False)["model_state"]
        for k in avg_state:
            avg_state[k] += sd[k].float()
    for k in avg_state:
        avg_state[k] /= len(ckpt_paths)
        avg_state[k] = avg_state[k].to(first["model_state"][k].dtype)
    return avg_state, meta


def load_inputs(path: str) -> list[dict]:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        with open(p, newline="", encoding="utf-8-sig", errors="replace") as f:
            return [{"ID": str(r["ID"]).strip(), "Franco": r["Franco"] or ""} for r in csv.DictReader(f)]
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="One or more checkpoint paths (averaged if >1)")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path stored in checkpoint")
    ap.add_argument("--input", required=True, help="Input JSONL (dev_docs.jsonl) or test CSV")
    ap.add_argument("--out", required=True, help="Output JSONL (or .csv for submission)")
    ap.add_argument("--beam-size", type=int, default=4)
    ap.add_argument("--length-penalty", type=float, default=0.6)
    ap.add_argument("--batch-lines", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--max-chunk-chars", type=int, default=250,
                    help="Losslessly split long lines > N chars before decoding (0 disables chunking)")
    ap.add_argument("--reverse-target", action="store_true",
                    help="Reverse decoded target token IDs (auto-enabled if checkpoint meta has reverse_target=True)")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict, meta = load_averaged_state(args.ckpt, device)
    reverse_target = bool(args.reverse_target or meta.get("reverse_target", False))
    tok_path = args.tokenizer or meta["tokenizer"]
    tokenizer = load_tokenizer(tok_path)

    model = build_model(meta["model"], meta["size"], vocab_size=meta["vocab_size"], pad_id=PAD_ID).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    docs = load_inputs(args.input)
    all_lines: list[str] = []
    doc_layouts: list[tuple[int, int, list[tuple[bool, str, list[str]]]]] = []
    for doc in docs:
        chunks, layout = split_doc_into_chunks(doc["Franco"], max_chunk_chars=args.max_chunk_chars)
        start = len(all_lines)
        all_lines.extend(chunks)
        doc_layouts.append((start, len(all_lines), layout))

    encoded = [tokenizer.encode(ln, add_bos=False, add_eos=True)[: args.max_seq_len] for ln in all_lines]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    decoded_lines = [""] * len(all_lines)

    t0 = time.time()
    use_amp = args.fp16 and device.type == "cuda"
    print(
        f"Decoding {len(docs):,} docs ({len(all_lines):,} lines) | beam={args.beam_size} | "
        f"reverse_target={reverse_target} | device={device}",
        flush=True,
    )
    for pos in tqdm(range(0, len(order), args.batch_lines), desc="Decoding"):
        idx_chunk = order[pos : pos + args.batch_lines]
        src_ids = pad_batch([encoded[i] for i in idx_chunk], PAD_ID).to(device)
        max_new = min(args.max_seq_len, int(src_ids.size(1) * 1.4) + 16)
        with torch.amp.autocast("cuda", enabled=use_amp):
            if args.beam_size > 1:
                pred_ids = model.beam_decode(
                    src_ids,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                    beam_size=args.beam_size,
                    max_new_tokens=max_new,
                    length_penalty=args.length_penalty,
                )
            else:
                pred_ids = model.greedy_decode(src_ids, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=max_new)
        for orig_i, ids in zip(idx_chunk, pred_ids):
            if reverse_target:
                clean = []
                for tok_i in ids:
                    tok_i = int(tok_i)
                    if tok_i == EOS_ID:
                        break
                    if tok_i in (PAD_ID, BOS_ID):
                        continue
                    clean.append(tok_i)
                decoded_lines[orig_i] = tokenizer.decode(clean[::-1])
            else:
                decoded_lines[orig_i] = tokenizer.decode(ids)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["ID", "Egyptian"])
            for doc, (start, end, layout) in zip(docs, doc_layouts):
                w.writerow([doc["ID"], rejoin_doc_from_chunks(decoded_lines[start:end], layout)])
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            for doc, (start, end, layout) in zip(docs, doc_layouts):
                pred_doc = rejoin_doc_from_chunks(decoded_lines[start:end], layout)
                f.write(json.dumps({"ID": str(doc["ID"]), "prediction": pred_doc}, ensure_ascii=False) + "\n")

    print(f"Done in {time.time()-t0:.1f}s. Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
