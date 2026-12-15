import torch
import torch.nn.functional as F

from vocab import Collator, make_batches, to_device, latin_token_ids, PAD, UNK


def _autocast(device, use_bf16=False):
    dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    return torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda"))


def translate(model, src_vocab, tgt_vocab, pairs, device, beam=1, nbest=1,
              max_tokens=48000, arabic_only=True, use_bf16=False):
    was_training = model.training
    model.eval()
    model.banned = latin_token_ids(tgt_vocab, device) if arabic_only else None
    coll = Collator(src_vocab, tgt_vocab)
    out = [None] * len(pairs)
    mt = max_tokens // (beam if beam > 1 else 1)
    # reverse decoded output back to normal reading order for r2l models
    rev = getattr(model, "reverse_tgt", False)
    dec = (lambda t: tgt_vocab.decode(t)[::-1]) if rev else tgt_vocab.decode

    for group in make_batches(pairs, mt, shuffle=False):
        _, batch, _ = coll([(i,) + pairs[i] for i in group])
        batch = to_device(batch, device)
        max_len = int(max(len(pairs[i][0]) for i in group) * 1.3) + 10
        with _autocast(device, use_bf16=use_bf16):
            if beam > 1 and hasattr(model, "beam"):
                res = model.beam(batch, max_len, k=beam, nbest=nbest, min_ratio=0.5)
                for i, hyps in zip(group, res):
                    out[i] = [(s, dec(t)) for s, t in hyps] if nbest > 1 else dec(hyps[0][1])
            else:
                for i, seq in zip(group, model.greedy(batch, max_len)):
                    out[i] = dec(seq)

    model.train(was_training)
    return out


@torch.no_grad()
def seq2seq_scores(model, src_vocab, tgt_vocab, srcs, texts, device, max_tokens=24000, use_bf16=False):
    # teacher-forced mean log-probability per character (including eos)
    model.eval()
    coll = Collator(src_vocab, tgt_vocab, reverse_tgt=getattr(model, "reverse_tgt", False))
    pairs = list(zip(srcs, texts))
    out = [None] * len(pairs)
    for group in make_batches(pairs, max_tokens, shuffle=False):
        _, batch, tgt = coll([(i,) + pairs[i] for i in group])
        batch, tgt = to_device(batch, device), tgt.to(device)
        with _autocast(device, use_bf16=use_bf16):
            logits = model(batch, tgt[:, :-1])
        lp = logits.float().log_softmax(-1).gather(-1, tgt[:, 1:, None]).squeeze(-1)
        mask = tgt[:, 1:] != PAD
        avg = ((lp * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()
        for i, val in zip(group, avg):
            out[i] = val
    return out


@torch.no_grad()
def ctc_scores(model, src_vocab, tgt_vocab, srcs, cand_lists, device, max_tokens=6000):
    # monotonic ctc log-likelihood per character for each candidate
    model.eval()
    coll = Collator(src_vocab, tgt_vocab)
    pairs = [(s, "") for s in srcs]
    out = [None] * len(srcs)
    for group in make_batches(pairs, max_tokens, shuffle=False):
        _, batch, _ = coll([(i,) + pairs[i] for i in group])
        lp, in_lens = model.logprobs(to_device(batch, device))
        idx, tgts, lens = [], [], []
        for row, i in enumerate(group):
            for txt in cand_lists[i]:
                ids = [tgt_vocab.stoi.get(ch, UNK) for ch in txt] or [UNK]
                idx.append(row)
                tgts.append(ids)
                lens.append(len(ids))
        max_t = max(lens)
        y = torch.tensor([t + [PAD] * (max_t - len(t)) for t in tgts], device=device)
        rows = torch.tensor(idx, device=device)
        ln = torch.tensor(lens, device=device)
        nll = F.ctc_loss(
            lp[rows].transpose(0, 1), y, in_lens[rows], ln,
            blank=PAD, reduction="none", zero_infinity=True,
        )
        per_char = (-nll / (ln + 1)).tolist()
        pos = 0
        for i in group:
            n = len(cand_lists[i])
            out[i] = per_char[pos:pos + n]
            pos += n
    return out
