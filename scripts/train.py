"""
Unified training CLI for Franco -> Egyptian Arabic seq2seq models.

Examples:
  # Local GTX 1650 (small ~7.3M, BPE-4k + BPE-dropout p=0.1)
  .venv/bin/python scripts/train.py \
      --model transformer --size small \
      --tokenizer data/tokenizers/sp_bpe_4k.model \
      --sampling-alpha 0.1 --fp16 \
      --max-tokens 4096 --grad-accum 4 \
      --output-dir outputs/transformer_small_bpe4k

  # Kaggle T4 (base ~38M, BPE-4k + BPE-dropout p=0.1)
  python scripts/train.py \
      --model transformer --size base \
      --tokenizer data/tokenizers/sp_bpe_4k.model \
      --sampling-alpha 0.1 --fp16 \
      --max-tokens 16384 --grad-accum 2 \
      --max-steps 50000 --eval-every 2500 \
      --output-dir outputs/transformer_base_bpe4k
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import StreamingBucketedDataset, pad_batch
from src.metrics import compute_metrics
from src.models import AVAILABLE_MODELS, build_model, count_parameters
from src.preprocessing import (
    rejoin_doc_from_chunks,
    split_doc_into_chunks,
    strip_tashkeel_and_tatweel,
)
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID, BaseTokenizer, load_tokenizer


def get_lr(step: int, max_lr: float, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _decode_pred_ids(tokenizer: BaseTokenizer, ids: list[int], reverse_target: bool) -> str:
    if not reverse_target:
        return tokenizer.decode(ids)
    clean = []
    for i in ids:
        i = int(i)
        if i == EOS_ID:
            break
        if i in (PAD_ID, BOS_ID):
            continue
        clean.append(i)
    return tokenizer.decode(clean[::-1])


@torch.no_grad()
def evaluate_dev_docs(
    model: nn.Module,
    tokenizer: BaseTokenizer,
    dev_docs: list[dict],
    device: torch.device,
    eval_batch_lines: int = 64,
    max_seq_len: int = 384,
    max_chunk_chars: int = 250,
    use_fp16: bool = False,
    keep_tashkeel: bool = False,
    reverse_target: bool = False,
) -> dict:
    """Run batched greedy chunk decoding, rejoin original layouts, and score doc-level CER/WER/EM."""
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    all_lines: list[str] = []
    doc_layouts: list[tuple[int, int, list[tuple[bool, str, list[str]]]]] = []

    for doc in dev_docs:
        chunks, layout = split_doc_into_chunks(doc["Franco"], max_chunk_chars=max_chunk_chars)
        start = len(all_lines)
        all_lines.extend(chunks)
        doc_layouts.append((start, len(all_lines), layout))

    # Sort lines by encoded length for fast batched decoding
    encoded = [tokenizer.encode(ln, add_bos=False, add_eos=True)[:max_seq_len] for ln in all_lines]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    decoded_lines = [""] * len(all_lines)

    amp_enabled = use_fp16 and device.type == "cuda"
    for pos in tqdm(range(0, len(order), eval_batch_lines), desc="Eval decode", leave=False):
        idx_chunk = order[pos : pos + eval_batch_lines]
        batch_seqs = [encoded[i] for i in idx_chunk]
        src_ids = pad_batch(batch_seqs, PAD_ID).to(device)
        max_new = min(max_seq_len, int(src_ids.size(1) * 1.4) + 16)
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            pred_ids = model.greedy_decode(src_ids, bos_id=BOS_ID, eos_id=EOS_ID, max_new_tokens=max_new)
        for orig_i, ids in zip(idx_chunk, pred_ids):
            decoded_lines[orig_i] = _decode_pred_ids(tokenizer, ids, reverse_target)

    preds, refs = [], []
    for doc, (start, end, layout) in zip(dev_docs, doc_layouts):
        pred_doc = rejoin_doc_from_chunks(decoded_lines[start:end], layout)
        if keep_tashkeel:
            preds.append(pred_doc)
            refs.append(doc["Egyptian"])
        else:
            preds.append(strip_tashkeel_and_tatweel(pred_doc))
            refs.append(strip_tashkeel_and_tatweel(doc["Egyptian"]))

    return compute_metrics(preds, refs)


def load_init_weights(model: nn.Module, ckpt_path: str | Path, device: torch.device) -> None:
    """Warm-start model weights from a checkpoint, supporting prefix-extended vocabularies."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src_state = ckpt["model_state"]
    dst_state = model.state_dict()
    loaded = {}
    for k, v in src_state.items():
        if k not in dst_state:
            continue
        if v.shape == dst_state[k].shape:
            loaded[k] = v.to(dst_state[k].dtype)
        elif k in ("embed.weight", "lm_head.weight") and v.ndim == 2 and v.size(1) == dst_state[k].size(1) and v.size(0) < dst_state[k].size(0):
            # Copy old vocab rows into [0:old_v], keeping newly appended rows randomly initialized
            merged = dst_state[k].clone()
            merged[: v.size(0)] = v.to(merged.dtype)
            loaded[k] = merged
        else:
            raise ValueError(f"Incompatible shape for {k}: ckpt {tuple(v.shape)} vs model {tuple(dst_state[k].shape)}")
    model.load_state_dict(loaded, strict=True)
    # Re-tie lm_head.weight to embed.weight if model ties them
    if hasattr(model, "lm_head") and hasattr(model, "embed"):
        model.lm_head.weight = model.embed.weight


def load_dev_subset(dev_file: str, ids_file: str | None, max_docs: int | None) -> list[dict]:
    allowed = None
    if ids_file and Path(ids_file).exists():
        allowed = set(json.loads(Path(ids_file).read_text(encoding="utf-8")))
    docs = []
    with open(dev_file, encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            r = json.loads(raw)
            if allowed is not None and str(r["ID"]) not in allowed:
                continue
            docs.append(r)
            if max_docs is not None and len(docs) >= max_docs:
                break
    return docs


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    epoch: int,
    best_cer: float,
    args: argparse.Namespace,
    vocab_size: int,
) -> None:
    model_cfg = model.cfg.to_dict() if hasattr(model, "cfg") and hasattr(model.cfg, "to_dict") else {}
    ckpt = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "step": step,
        "epoch": epoch,
        "best_cer": best_cer,
        "meta": {
            "model": args.model,
            "size": args.size,
            "vocab_size": vocab_size,
            "tokenizer": str(args.tokenizer),
            "sampling_alpha": args.sampling_alpha,
            "max_seq_len": args.max_seq_len,
            "keep_tashkeel": args.keep_tashkeel,
            "reverse_target": args.reverse_target,
            "model_config": model_cfg,
        },
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(ckpt, tmp)
    tmp.replace(path)

    # Also write human-readable run_info.json next to checkpoints
    info = {
        "model": args.model,
        "size": args.size,
        "n_params": count_parameters(model),
        "vocab_size": vocab_size,
        "tokenizer": str(args.tokenizer),
        "sampling_alpha": args.sampling_alpha,
        "max_seq_len": args.max_seq_len,
        "max_tokens": args.max_tokens,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "max_steps": args.max_steps,
        "keep_tashkeel": args.keep_tashkeel,
        "reverse_target": args.reverse_target,
        "init_from": args.init_from,
        "step": step,
        "epoch": epoch,
        "best_cer_pct": round(best_cer * 100, 4) if best_cer < 1e9 else None,
        "model_config": model_cfg,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (path.parent / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="transformer", choices=list(AVAILABLE_MODELS))
    ap.add_argument("--size", default="small", choices=["small", "medium", "base", "large"])
    ap.add_argument("--tokenizer", default="data/tokenizers/sp_bpe_4k.model")
    ap.add_argument("--sampling-alpha", type=float, default=0.1,
                    help="BPE-dropout p (for BPE) or Unigram alpha (0.0 disables sampling)")
    ap.add_argument("--sample-target", action="store_true", help="Also apply subword sampling on target")
    ap.add_argument("--train-file", default="data/train_lines.jsonl")
    ap.add_argument("--dev-file", default="data/dev_docs.jsonl")
    ap.add_argument("--dev-fast-ids", default="configs/dev_fast_ids.json")
    ap.add_argument("--dev-max-docs", type=int, default=None, help="Cap dev docs for smoke tests")
    ap.add_argument("--max-train-lines", type=int, default=None, help="Cap train lines per epoch")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--max-chunk-chars", type=int, default=250,
                    help="Losslessly chunk long lines > N chars during eval decoding (0 disables)")
    ap.add_argument("--bucket-buffer", type=int, default=4096)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=50000)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batch-lines", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--keep-tashkeel", action="store_true",
                    help="Preserve Arabic tashkeel/diacritics during training and raw dev CER evaluation")
    ap.add_argument("--reverse-target", action="store_true",
                    help="Train R2L (end-to-start) by reversing target token IDs; reversed back during eval/decode")
    ap.add_argument("--init-from", default=None,
                    help="Warm-start model weights from a checkpoint (fresh optimizer/LR schedule; supports extended vocab)")
    ap.add_argument("--resume", default=None, help="Path to checkpoint (e.g. outputs/.../last.pt)")
    ap.add_argument("--output-dir", default="outputs/transformer_small_bpe4k")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer)
    model = build_model(
        args.model, args.size, vocab_size=tokenizer.vocab_size, pad_id=PAD_ID, dropout=args.dropout
    ).to(device)
    n_params = count_parameters(model)
    print(
        f"Model: {args.model} ({args.size}) | Params: {n_params:,} ({n_params/1e6:.2f}M) | "
        f"Vocab: {tokenizer.vocab_size} ({args.tokenizer}) | sampling_alpha={args.sampling_alpha} | Device: {device}",
        flush=True,
    )

    # Separate weight decay (no decay on biases or LayerNorm)
    decay_params, no_decay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower():
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.98),
        eps=1e-9,
    )
    use_amp = args.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=args.label_smoothing)

    step = 0
    epoch = 0
    best_cer = float("inf")

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        step = int(ckpt["step"])
        epoch = int(ckpt.get("epoch", 0))
        best_cer = float(ckpt.get("best_cer", float("inf")))
        print(f"Resumed from {args.resume} at step={step}, epoch={epoch}, best_cer={best_cer*100:.2f}%", flush=True)
    elif args.init_from and Path(args.init_from).exists():
        load_init_weights(model, args.init_from, device)
        print(f"Warm-started weights from {args.init_from} (fresh optimizer & LR schedule)", flush=True)

    dev_docs = load_dev_subset(args.dev_file, args.dev_fast_ids, args.dev_max_docs)
    print(f"Loaded {len(dev_docs)} dev docs for periodic evaluation.", flush=True)

    dataset = StreamingBucketedDataset(
        jsonl_path=args.train_file,
        tokenizer=tokenizer,
        max_tokens=args.max_tokens,
        max_seq_len=args.max_seq_len,
        sampling_alpha=args.sampling_alpha,
        sample_target=args.sample_target,
        bucket_buffer=args.bucket_buffer,
        max_lines=args.max_train_lines,
        seed=args.seed,
        keep_tashkeel=args.keep_tashkeel,
        reverse_target=args.reverse_target,
    )

    log_path = out_dir / "train_log.jsonl"
    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_count = 0
    running_loss = 0.0
    running_tokens = 0
    t_log = time.time()

    while step < args.max_steps:
        dataset.set_epoch(epoch)
        for src_ids, tgt_ids in dataset:
            src_ids = src_ids.to(device, non_blocking=True)
            tgt_ids = tgt_ids.to(device, non_blocking=True)
            tgt_in = tgt_ids[:, :-1]
            tgt_out = tgt_ids[:, 1:]

            with torch.amp.autocast("cuda", enabled=use_amp):
                if args.model == "bilstm_ctc":
                    loss = model.ctc_loss(src_ids, tgt_ids, eos_id=EOS_ID)
                else:
                    logits = model(src_ids, tgt_in)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
                scaled_loss = loss / args.grad_accum

            scaler.scale(scaled_loss).backward()
            n_tok = int(tgt_out.ne(PAD_ID).sum().item())
            running_loss += float(loss.item()) * n_tok
            running_tokens += n_tok
            accum_count += 1

            if accum_count < args.grad_accum:
                continue

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            lr = get_lr(step, args.lr, args.warmup_steps, args.max_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            accum_count = 0
            step += 1

            if step % args.log_every == 0 or step == 1:
                dt = max(1e-6, time.time() - t_log)
                avg_loss = running_loss / max(1, running_tokens)
                tok_s = running_tokens / dt
                print(
                    f"step={step:>6d}/{args.max_steps} | ep={epoch} | loss={avg_loss:.4f} | "
                    f"lr={lr:.2e} | {tok_s:,.0f} tgt_tok/s",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as fl:
                    fl.write(json.dumps({"step": step, "epoch": epoch, "loss": round(avg_loss, 5), "lr": lr}) + "\n")
                running_loss = 0.0
                running_tokens = 0
                t_log = time.time()

            if step % args.save_every == 0 or step == args.max_steps:
                save_checkpoint(
                    out_dir / "last.pt", model, optimizer, scaler, step, epoch, best_cer, args, tokenizer.vocab_size
                )

            if step % args.eval_every == 0 or step == args.max_steps:
                t_ev = time.time()
                metrics = evaluate_dev_docs(
                    model,
                    tokenizer,
                    dev_docs,
                    device,
                    eval_batch_lines=args.eval_batch_lines,
                    max_seq_len=args.max_seq_len,
                    max_chunk_chars=args.max_chunk_chars,
                    use_fp16=args.fp16,
                    keep_tashkeel=args.keep_tashkeel,
                    reverse_target=args.reverse_target,
                )
                cer = metrics["cer"]
                print(
                    f"[EVAL step={step}] CER={cer*100:.2f}% | WER={metrics['wer']*100:.2f}% | "
                    f"EM={metrics['exact_match']*100:.2f}% ({metrics['n_docs']} docs in {time.time()-t_ev:.1f}s)",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as fl:
                    fl.write(json.dumps({
                        "step": step,
                        "eval_cer_pct": round(cer * 100, 4),
                        "eval_wer_pct": round(metrics["wer"] * 100, 4),
                        "eval_em_pct": round(metrics["exact_match"] * 100, 4),
                        "eval_docs": metrics["n_docs"],
                    }) + "\n")
                if cer < best_cer:
                    best_cer = cer
                    save_checkpoint(
                        out_dir / "best.pt", model, optimizer, scaler, step, epoch, best_cer, args, tokenizer.vocab_size
                    )
                    print(f"  -> New best.pt saved (CER={best_cer*100:.2f}%)", flush=True)
                model.train()
                t_log = time.time()

            if step >= args.max_steps:
                break

        epoch += 1

    print(f"Training complete. Best dev CER: {best_cer*100:.2f}%. Checkpoints in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
