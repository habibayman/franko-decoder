import argparse
import collections
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import build_model, load_checkpoint, save_checkpoint
from scoring import translate
from vocab import CharVocab, TargetVocab, Collator, make_batches, to_device


class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        s, t = self.pairs[i]
        return i, s, t


def load_pairs(path, limit=None):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pairs.append((d["src"], d["tgt"]))
            if limit and len(pairs) >= limit:
                break
    return pairs


def corpus_cer(preds, refs):
    errs = sum(Levenshtein.distance(p, r) for p, r in zip(preds, refs))
    chars = max(1, sum(len(r) for r in refs))
    return errs / chars


def main():
    parser = argparse.ArgumentParser(description="Train a character TransformerV2 or CTC model.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--model",
        choices=["transformer_v2", "transformer_v2_48m", "transformer_v2_49m_d6", "transformer_v2_80m", "ctc"],
        default="transformer_v2_80m",
    )
    parser.add_argument("--init")
    parser.add_argument("--reverse-tgt", action="store_true")
    parser.add_argument("--minutes", type=float, default=300.0)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--drop", type=float, default=0.08)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--case-dropout", type=float, default=0.25)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--save-every", type=float, default=20.0)
    parser.add_argument("--keep", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pairs = load_pairs(args.train)
    dev_pairs = load_pairs(args.dev)
    random.Random(1).shuffle(dev_pairs)
    dev_small = dev_pairs[:400]

    if args.init:
        model, src_vocab, tgt_vocab, ck = load_checkpoint(args.init, device)
        model.train()
        args.model = ck["kind"]
    else:
        src_vocab = CharVocab().fit(train_pairs)
        counts = collections.Counter()
        for _, t in train_pairs[:300000]:
            counts.update(t)
        tgt_vocab = TargetVocab(counter=counts)
        model = build_model(args.model, src_vocab, len(tgt_vocab.itos)).to(device)

    model.reverse_tgt = bool(args.reverse_tgt)
    model.label_smoothing = float(args.label_smoothing)
    # override dropout on both nn.dropout modules and attention layers
    for mod in model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = args.drop
        if hasattr(mod, "drop") and isinstance(mod.drop, float):
            mod.drop = args.drop

    nparams = sum(p.numel() for p in model.parameters())
    print(f"{args.model} | train={len(train_pairs):,} | params={nparams/1e6:.2f}M | reverse={args.reverse_tgt}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda" and not args.bf16))
    ds = PairDataset(train_pairs)
    budget = args.minutes * 60.0
    warm = 500 if args.init else (2500 // max(1, args.grad_accum))
    ga = max(1, args.grad_accum)

    t0, last_save, saved = time.time(), time.time(), []
    step, epoch, stop = 0, 0, False

    while not stop:
        epoch += 1
        loader = DataLoader(
            ds,
            batch_sampler=make_batches(train_pairs, args.max_tokens, shuffle=True, seed=args.seed + epoch),
            collate_fn=Collator(src_vocab, tgt_vocab, args.case_dropout, reverse_tgt=args.reverse_tgt),
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            prefetch_factor=4 if args.workers else None,
        )
        micro, acc_loss = 0, 0.0
        opt.zero_grad(set_to_none=True)
        for _, batch, tgt in loader:
            frac = (time.time() - t0) / budget
            if frac >= 1.0:
                stop = True
                break
            batch = to_device(batch, device)
            tgt = tgt.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss = model.loss(batch, tgt)
            acc_loss += loss.item()
            scaler.scale(loss / ga).backward()
            micro += 1
            if micro < ga:
                continue

            # linear warmup followed by cosine decay down to 2% of peak lr
            lr = args.lr * min(1.0, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02)
            for g in opt.param_groups:
                g["lr"] = lr
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

            avg_loss = acc_loss / ga
            micro, acc_loss = 0, 0.0
            step += 1

            if step % 200 == 0:
                print(f"ep {epoch} step {step} loss {avg_loss:.3f} lr {lr:.2e} {(time.time()-t0)/60:.1f}m", flush=True)
            if step % args.eval_every == 0:
                preds = translate(model, src_vocab, tgt_vocab, dev_small, device, beam=1, arabic_only=True, use_bf16=args.bf16)
                cer = corpus_cer(preds, [t for _, t in dev_small])
                print(f"  dev400 CER {cer*100:.2f}%", flush=True)
            if args.save_every and (time.time() - last_save) >= args.save_every * 60:
                ckpt_path = os.path.join(args.out, f"ckpt_step{step}.pt")
                save_checkpoint(ckpt_path, model, src_vocab, tgt_vocab, vars(args))
                saved.append(ckpt_path)
                last_save = time.time()
                while args.keep and len(saved) > args.keep:
                    old = saved.pop(0)
                    if os.path.exists(old):
                        os.remove(old)

    save_checkpoint(os.path.join(args.out, "model.pt"), model, src_vocab, tgt_vocab, vars(args))
    print(f"Saved {os.path.join(args.out, 'model.pt')} ({step} steps)", flush=True)


if __name__ == "__main__":
    main()
