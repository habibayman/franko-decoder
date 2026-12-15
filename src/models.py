import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from vocab import CharVocab, TargetVocab, PAD, SOS, EOS, SRC_PAD


class CharEmb(nn.Module):
    def __init__(self, vocab_size, dim=128):
        super().__init__()
        self.e = nn.Embedding(vocab_size, dim, padding_idx=SRC_PAD)
        self.dim = dim

    def forward(self, b):
        return self.e(b["ids"]), b["ids"] != SRC_PAD


class CTCModel(nn.Module):
    # emit 2 output slots per input char so ctc can insert blanks between repeats
    UP = 2

    def __init__(self, inp, vocab_size, hid=320, layers=3, drop=0.2):
        super().__init__()
        self.inp = inp
        self.enc = nn.LSTM(inp.dim, hid, layers, batch_first=True, bidirectional=True, dropout=drop)
        self.out = nn.Linear(2 * hid, self.UP * vocab_size)
        self.drop = nn.Dropout(drop)
        self.vt = vocab_size

    def logprobs(self, b):
        x, mask = self.inp(b)
        lens = mask.sum(1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.drop(x), lens.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.enc(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.size(1))
        logits = self.out(self.drop(h)).view(x.size(0), x.size(1) * self.UP, self.vt)
        return logits.float().log_softmax(-1), lens * self.UP

    def loss(self, b, tgt):
        lp, in_lens = self.logprobs(b)
        # drop sos and treat eos as blank for ctc alignment
        y = tgt[:, 1:].masked_fill(tgt[:, 1:] == EOS, PAD)
        tgt_lens = (y != PAD).sum(1)
        return F.ctc_loss(lp.transpose(0, 1), y, in_lens, tgt_lens, blank=PAD, zero_infinity=True)

    @torch.no_grad()
    def greedy(self, b, max_len=None):
        lp, lens = self.logprobs(b)
        if getattr(self, "banned", None) is not None:
            lp = lp.clone()
            lp[..., self.banned] = float("-inf")
        best = lp.argmax(-1).tolist()
        res = []
        for seq, length in zip(best, lens.tolist()):
            # ctc collapse: merge adjacent repeats and drop blanks
            out, prev = [], None
            for tok in seq[:length]:
                if tok != prev and tok != PAD:
                    out.append(tok)
                prev = tok
            res.append(out + [EOS])
        return res


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        rms = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype)
        return x * rms * self.w


def rope_cos_sin(length, dh, device, dtype, base=10000.0, offset=0):
    half = dh // 2
    freq = base ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
    ang = torch.arange(offset, offset + length, device=device, dtype=torch.float32)[:, None] * freq[None]
    return ang.cos().to(dtype), ang.sin().to(dtype)


def apply_rope(x, cos, sin):
    # rotate query/key pairs by position angle (rotary embeddings)
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def rope(x, base=10000.0, offset=0):
    cos, sin = rope_cos_sin(x.size(2), x.size(3), x.device, x.dtype, base=base, offset=offset)
    return apply_rope(x, cos, sin)


class MHA(nn.Module):
    def __init__(self, d, heads, drop, use_rope):
        super().__init__()
        self.h = heads
        self.dh = d // heads
        self.use_rope = use_rope
        self.drop = drop
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def project_kv(self, src):
        B, Lk, _ = src.shape
        k = self.k(src).view(B, Lk, self.h, self.dh).transpose(1, 2)
        v = self.v(src).view(B, Lk, self.h, self.dh).transpose(1, 2)
        return k, v

    def forward(self, x, mem=None, key_mask=None, causal=False, offset=0, kv_cache=None, pre_kv=None, rope_cs=None):
        B, Lq, _ = x.shape
        q = self.q(x).view(B, Lq, self.h, self.dh).transpose(1, 2)
        if pre_kv is not None:
            k, v = pre_kv
            Lk = k.size(2)
        else:
            src = x if mem is None else mem
            Lk = src.size(1)
            k = self.k(src).view(B, Lk, self.h, self.dh).transpose(1, 2)
            v = self.v(src).view(B, Lk, self.h, self.dh).transpose(1, 2)
            if self.use_rope:
                if rope_cs is not None:
                    q, k = apply_rope(q, *rope_cs), apply_rope(k, *rope_cs)
                else:
                    q, k = rope(q, offset=offset), rope(k, offset=offset)
            if kv_cache is not None:
                # write current step k/v into preallocated buffer and attend to prefix
                k_buf, v_buf = kv_cache
                k_buf[:, :, offset:offset + Lq] = k
                v_buf[:, :, offset:offset + Lq] = v
                k = k_buf[:, :, :offset + Lq]
                v = v_buf[:, :, :offset + Lq]
                Lk = offset + Lq

        mask = None
        if key_mask is not None:
            mask = key_mask[:, None, None, :].expand(B, 1, Lq, Lk)
        if causal and Lq > 1:
            cm = torch.ones(Lq, Lk, dtype=torch.bool, device=x.device).tril(diagonal=Lk - Lq)
            mask = cm[None, None] if mask is None else mask & cm[None, None]
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0
        )
        return self.o(y.transpose(1, 2).reshape(B, Lq, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, ff, drop):
        super().__init__()
        self.w1 = nn.Linear(d, ff, bias=False)
        self.w3 = nn.Linear(d, ff, bias=False)
        self.w2 = nn.Linear(ff, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.w2(self.drop(F.silu(self.w1(x)) * self.w3(x)))


class EncLayer(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.att = MHA(d, heads, drop, use_rope=True)
        self.n2 = RMSNorm(d)
        self.ff = SwiGLU(d, ff, drop)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        x = x + self.drop(self.att(self.n1(x), key_mask=mask))
        return x + self.drop(self.ff(self.n2(x)))


class DecLayer(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.self_att = MHA(d, heads, drop, use_rope=True)
        self.n2 = RMSNorm(d)
        self.cross = MHA(d, heads, drop, use_rope=False)
        self.n3 = RMSNorm(d)
        self.ff = SwiGLU(d, ff, drop)
        self.drop = nn.Dropout(drop)

    def forward(self, y, ymask, mem, mmask, offset=0, kv_cache=None, cross_kv=None, rope_cs=None):
        y = y + self.drop(self.self_att(
            self.n1(y), key_mask=ymask, causal=(kv_cache is None),
            offset=offset, kv_cache=kv_cache, rope_cs=rope_cs,
        ))
        y = y + self.drop(self.cross(self.n2(y), mem=mem, key_mask=mmask, pre_kv=cross_kv))
        return y + self.drop(self.ff(self.n3(y)))


class TransformerV2(nn.Module):
    def __init__(self, inp, vocab_size, d=384, heads=6, ff=1024, enc_layers=6, dec_layers=3, drop=0.1):
        super().__init__()
        self.inp = inp
        self.d = d
        self.proj = nn.Linear(inp.dim, d)
        self.temb = nn.Embedding(vocab_size, d, padding_idx=PAD)
        self.enc = nn.ModuleList(EncLayer(d, heads, ff, drop) for _ in range(enc_layers))
        self.dec = nn.ModuleList(DecLayer(d, heads, ff, drop) for _ in range(dec_layers))
        self.enorm = RMSNorm(d)
        self.dnorm = RMSNorm(d)
        # tie output projection to target embeddings
        self.out = nn.Linear(d, vocab_size, bias=False)
        self.out.weight = self.temb.weight
        self.drop = nn.Dropout(drop)
        nn.init.normal_(self.temb.weight, std=d ** -0.5)

    def encode(self, b):
        x, mask = self.inp(b)
        x = self.drop(self.proj(x))
        for layer in self.enc:
            x = layer(x, mask)
        return self.enorm(x), mask

    def decode(self, mem, mask, y):
        # scale embeddings back to unit variance to match normal(0, d^-0.5) init
        z = self.drop(self.temb(y) * math.sqrt(self.d))
        ym = y != PAD
        for layer in self.dec:
            z = layer(z, ym, mem, mask)
        return self.out(self.dnorm(z))

    def forward(self, b, tgt_in):
        mem, mask = self.encode(b)
        return self.decode(mem, mask, tgt_in)

    def loss(self, b, tgt):
        logits = self(b, tgt[:, :-1])
        return F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            tgt[:, 1:].reshape(-1),
            ignore_index=PAD,
            label_smoothing=getattr(self, "label_smoothing", 0.05),
        )

    def init_cache(self, mem, max_steps, repeat=1):
        # precompute cross-attention k/v, rope table, and empty self-attention buffers
        B = mem.size(0)
        h, dh = self.dec[0].self_att.h, self.dec[0].self_att.dh
        cross_kv = []
        for layer in self.dec:
            ck, cv = layer.cross.project_kv(mem)
            if repeat > 1:
                ck = ck.repeat_interleave(repeat, 0)
                cv = cv.repeat_interleave(repeat, 0)
            cross_kv.append((ck, cv))
        dtype = cross_kv[0][0].dtype
        self_kv = [
            (
                torch.empty(B * repeat, h, max_steps, dh, device=mem.device, dtype=dtype),
                torch.empty(B * repeat, h, max_steps, dh, device=mem.device, dtype=dtype),
            )
            for _ in self.dec
        ]
        cos, sin = rope_cos_sin(max_steps, dh, mem.device, dtype)
        return self_kv, cross_kv, (cos, sin)

    def decode_step(self, y_tok, mmask, self_kv, cross_kv, offset, rope_table=None):
        z = self.temb(y_tok) * math.sqrt(self.d)
        rcs = (rope_table[0][offset:offset + 1], rope_table[1][offset:offset + 1]) if rope_table is not None else None
        for layer, skv, ckv in zip(self.dec, self_kv, cross_kv):
            z = layer(z, None, None, mmask, offset=offset, kv_cache=skv, cross_kv=ckv, rope_cs=rcs)
        return self.out(self.dnorm(z)).squeeze(1)

    @torch.no_grad()
    def greedy(self, b, max_len):
        mem, mask = self.encode(b)
        B = mem.size(0)
        self_kv, cross_kv, rope_tbl = self.init_cache(mem, max_len + 1)
        y = torch.full((B, 1), SOS, dtype=torch.long, device=mem.device)
        outs = []
        done = torch.zeros(B, dtype=torch.bool, device=mem.device)
        for t in range(max_len):
            logits = self.decode_step(y, mask, self_kv, cross_kv, offset=t, rope_table=rope_tbl)
            if getattr(self, "banned", None) is not None:
                logits[..., self.banned] = -1e4
            nxt = logits.argmax(-1, keepdim=True).masked_fill(done[:, None], PAD)
            outs.append(nxt)
            done |= nxt.squeeze(1) == EOS
            y = nxt
            if (t & 7) == 7 and done.all():
                break
        return torch.cat(outs, 1).tolist()

    @torch.no_grad()
    def beam(self, b, max_len, k=5, alpha=1.0, nbest=1, min_ratio=0.5):
        mem, mask = self.encode(b)
        B, dev = mem.size(0), mem.device
        # block early eos before min_ratio * input length
        min_len = (mask.sum(1).float() * min_ratio).repeat_interleave(k)
        min_len_min = int(min_len.min().item())
        self_kv, cross_kv, rope_tbl = self.init_cache(mem, max_len + 1, repeat=k)
        mask = mask.repeat_interleave(k, 0)
        scores = torch.full((B, k), -1e9, device=dev)
        scores[:, 0] = 0.0
        seqs = torch.zeros(B * k, 0, dtype=torch.long, device=dev)
        y = torch.full((B * k, 1), SOS, dtype=torch.long, device=dev)
        finished = [[] for _ in range(B)]
        V = self.out.out_features
        base_idx = torch.arange(B, device=dev)[:, None] * k

        for t in range(max_len):
            logp = self.decode_step(y, mask, self_kv, cross_kv, offset=t, rope_table=rope_tbl).float().log_softmax(-1)
            if t + 1 < min_len_min:
                logp[:, EOS] = -1e9
            else:
                logp[:, EOS] = logp[:, EOS].masked_fill(t + 1 < min_len, -1e9)
            if getattr(self, "banned", None) is not None:
                logp[:, self.banned] = -1e9

            if t + 1 >= min_len_min:
                eos = (scores.view(-1) + logp[:, EOS]).view(B, k) / ((t + 1) ** alpha)
                eos_cpu, seqs_cpu = eos.tolist(), None
                for bi in range(B):
                    for j in range(k):
                        if eos_cpu[bi][j] > -1e8:
                            if seqs_cpu is None:
                                seqs_cpu = seqs.tolist()
                            finished[bi].append((eos_cpu[bi][j], seqs_cpu[bi * k + j]))

            logp[:, EOS] = -1e9
            cand = (scores.view(-1, 1) + logp).view(B, k * V)
            topv, topi = cand.topk(k, dim=1)
            src = (base_idx + topi // V).view(-1)
            tok = (topi % V).view(-1, 1)
            # reorder kv-cache rows to follow surviving beam parents
            for kb, vb in self_kv:
                kb[:, :, :t + 1] = kb[src, :, :t + 1]
                vb[:, :, :t + 1] = vb[src, :, :t + 1]
            seqs = torch.cat([seqs[src], tok], 1)
            scores = topv
            y = tok

            if t + 1 >= min_len_min and (t & 3) == 3:
                alive_best = (scores.max(1).values / ((t + 1) ** alpha)).tolist()
                if all(
                    len(f) >= nbest and sorted(f, reverse=True)[nbest - 1][0] > a
                    for f, a in zip(finished, alive_best)
                ):
                    break

        res = []
        sc = (scores / (max(1, seqs.size(1)) ** alpha)).tolist()
        sq = seqs.tolist()
        for bi in range(B):
            f = finished[bi] or [(sc[bi][j], sq[bi * k + j]) for j in range(k)]
            res.append(sorted(f, key=lambda x: -x[0])[:nbest])
        return res


def build_model(kind, src_vocab, tgt_vocab_size):
    inp = CharEmb(len(src_vocab.itos), src_vocab.emb)
    if kind == "transformer_v2":
        return TransformerV2(inp, tgt_vocab_size)
    if kind == "transformer_v2_48m":
        return TransformerV2(inp, tgt_vocab_size, d=512, heads=8, ff=1536, enc_layers=8, dec_layers=4, drop=0.1)
    if kind == "transformer_v2_49m_d6":
        return TransformerV2(inp, tgt_vocab_size, d=512, heads=8, ff=1536, enc_layers=6, dec_layers=6, drop=0.05)
    if kind == "transformer_v2_80m":
        return TransformerV2(inp, tgt_vocab_size, d=640, heads=10, ff=1792, enc_layers=10, dec_layers=4, drop=0.1)
    if kind == "ctc":
        return CTCModel(inp, tgt_vocab_size)
    raise ValueError(f"Unsupported model kind: {kind}")


def save_checkpoint(path, model, src_vocab, tgt_vocab, args):
    torch.save(
        {
            "model": model.state_dict(),
            "repr_name": src_vocab.name,
            "repr_state": src_vocab.state(),
            "tgt_itos": tgt_vocab.itos,
            "kind": args["model"],
            "args": args,
        },
        path,
    )


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    src_vocab = CharVocab().load(ck["repr_state"])
    tgt_vocab = TargetVocab(itos=ck["tgt_itos"])
    model = build_model(ck["kind"], src_vocab, len(tgt_vocab.itos)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    model.reverse_tgt = bool(ck.get("args", {}).get("reverse_tgt", False))
    return model, src_vocab, tgt_vocab, ck
