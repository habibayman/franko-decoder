import collections
import random
import torch

PAD, SOS, EOS, UNK = 0, 1, 2, 3
SRC_PAD, SRC_UNK = 0, 1


def pad_2d(seqs, value=0):
    max_len = max(1, max(len(s) for s in seqs))
    return torch.tensor(
        [list(s) + [value] * (max_len - len(s)) for s in seqs],
        dtype=torch.long,
    )


class CharVocab:
    name, unit = "char", "char"

    def __init__(self, emb=128):
        self.emb = emb
        self.itos = []
        self.stoi = {}

    def fit(self, pairs):
        # count both raw and lowercased inputs to cover case dropout
        counts = collections.Counter()
        for src, _ in pairs:
            counts.update(src)
            counts.update(src.lower())
        self.itos = ["<pad>", "<unk>"] + sorted(k for k, n in counts.items() if n >= 5)
        self.stoi = {k: i for i, k in enumerate(self.itos)}
        return self

    def encode(self, text):
        return {"ids": [self.stoi.get(ch, SRC_UNK) for ch in text]}

    def collate(self, encs):
        return {"ids": pad_2d([e["ids"] for e in encs], value=SRC_PAD)}

    def state(self):
        return {"itos": self.itos}

    def load(self, state):
        self.itos = state["itos"]
        self.stoi = {k: i for i, k in enumerate(self.itos)}
        return self


class TargetVocab:
    def __init__(self, counter=None, itos=None, min_freq=20):
        if itos is not None:
            self.itos = itos
        else:
            self.itos = ["<pad>", "<sos>", "<eos>", "<unk>"] + sorted(
                k for k, n in counter.items() if n >= min_freq
            )
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def encode(self, text):
        return [SOS] + [self.stoi.get(c, UNK) for c in text] + [EOS]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > UNK:
                out.append(self.itos[i])
        return "".join(out)


class Collator:
    def __init__(self, src_vocab, tgt_vocab, case_dropout=0.0, reverse_tgt=False):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.case_dropout = case_dropout
        self.reverse_tgt = reverse_tgt

    def __call__(self, items):
        idx = [x[0] for x in items]
        srcs = [
            x[1].lower() if (self.case_dropout and random.random() < self.case_dropout) else x[1]
            for x in items
        ]
        batch = self.src_vocab.collate([self.src_vocab.encode(s) for s in srcs])
        if self.reverse_tgt:
            # reverse target text for right-to-left training
            tgts = [self.tgt_vocab.encode(x[2][::-1]) for x in items]
        else:
            tgts = [self.tgt_vocab.encode(x[2]) for x in items]
        return idx, batch, pad_2d(tgts, value=PAD)


def make_batches(pairs, max_tokens, shuffle=False, seed=0):
    # length-sort inputs to minimize padding inside each token-budget batch
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    batches, cur, max_len = [], [], 0
    for i in order:
        length = max(1, len(pairs[i][0]))
        if cur and max(max_len, length) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, max_len = [], 0
        cur.append(i)
        max_len = max(max_len, length)
    if cur:
        batches.append(cur)
    if shuffle:
        random.Random(seed).shuffle(batches)
    return batches


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def latin_token_ids(tgt_vocab, device):
    # ascii letter ids masked out when output must be arabic only
    ids = [
        i for i, ch in enumerate(tgt_vocab.itos)
        if i > UNK and len(ch) == 1 and ch.isascii() and ch.isalpha()
    ]
    return torch.tensor(ids, dtype=torch.long, device=device)
