"""Character vocabularies. Built from train segments only."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = (PAD, BOS, EOS, UNK)
PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3


class CharVocab:
    def __init__(self, chars: list[str], counts: dict[str, int] | None = None):
        self.itos = list(SPECIALS) + [c for c in chars if c not in SPECIALS]
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self.counts = counts or {}

    def __len__(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, counter: Counter, min_freq: int) -> "CharVocab":
        kept = [c for c, n in sorted(counter.items(), key=lambda x: (-x[1], x[0])) if n >= min_freq]
        return cls(kept, dict(counter))

    def encode(self, text: str) -> list[int]:
        get = self.stoi.get
        return [get(c, UNK_ID) for c in text]

    def decode(self, ids, strip_specials: bool = True) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS_ID and strip_specials:
                break
            if strip_specials and i < len(SPECIALS):
                continue
            out.append(self.itos[i])
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos, "counts": self.counts},
                                         ensure_ascii=False, indent=0))

    @classmethod
    def load(cls, path: str | Path) -> "CharVocab":
        d = json.loads(Path(path).read_text())
        v = cls(d["itos"][len(SPECIALS):], d.get("counts", {}))
        assert v.itos == d["itos"]
        return v

    def unk_rate(self) -> float:
        """Share of training chars that map to <unk>."""
        total = sum(self.counts.values())
        unk = sum(n for c, n in self.counts.items() if c not in self.stoi)
        return unk / max(total, 1)
