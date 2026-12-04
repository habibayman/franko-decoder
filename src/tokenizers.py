"""
Unified tokenizer interface across all feature representations:
  - SentencePieceTokenizer (Shared BPE + BPE-dropout, or Shared Unigram + subword reg)
  - CharTokenizer          (Shared character-level vocabulary)
  - WordTokenizer          (Shared word-level baseline vocabulary)

All tokenizers enforce identical special token IDs:
  PAD=0, BOS=1, EOS=2, UNK=3
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import sentencepiece as spm

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIALS = ("<pad>", "<bos>", "<eos>", "<unk>")

# Simple reversible-ish word/punct splitter for the word-level baseline
WORD_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class BaseTokenizer:
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    unk_id: int = UNK_ID

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, **kwargs) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: list[int]) -> str:
        raise NotImplementedError


class SentencePieceTokenizer(BaseTokenizer):
    def __init__(self, model_path: str | Path, model_type: str = "bpe"):
        self.model_path = str(model_path)
        self.model_type = model_type
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)
        assert self.sp.pad_id() == PAD_ID
        assert self.sp.bos_id() == BOS_ID
        assert self.sp.eos_id() == EOS_ID
        assert self.sp.unk_id() == UNK_ID

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        sampling: bool = False,
        alpha: float = 0.1,
        nbest_size: int = -1,
    ) -> list[int]:
        if sampling:
            if self.model_type == "bpe":
                ids = self.sp.encode(text, out_type=int, enable_sampling=True, alpha=alpha)
            else:
                ids = self.sp.encode(
                    text, out_type=int, enable_sampling=True, nbest_size=nbest_size, alpha=alpha
                )
        else:
            ids = self.sp.encode(text, out_type=int)
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: list[int]) -> str:
        clean = []
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID):
                continue
            clean.append(i)
        return self.sp.decode(clean)


class CharTokenizer(BaseTokenizer):
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {ch: i for i, ch in enumerate(itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, counter: Counter[str], min_freq: int = 20) -> "CharTokenizer":
        chars = [ch for ch, n in sorted(counter.items(), key=lambda x: (-x[1], x[0])) if n >= min_freq]
        itos = list(SPECIALS) + [c for c in chars if c not in SPECIALS]
        return cls(itos)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, **kwargs) -> list[int]:
        get = self.stoi.get
        ids = [get(ch, UNK_ID) for ch in text]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else "")
        return "".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"type": "char", "itos": self.itos}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )


class WordTokenizer(BaseTokenizer):
    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {tok: i for i, tok in enumerate(itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @classmethod
    def build(cls, counter: Counter[str], max_vocab: int = 50_000, min_freq: int = 5) -> "WordTokenizer":
        kept = [
            tok
            for tok, n in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
            if n >= min_freq and tok not in SPECIALS
        ][: max_vocab - len(SPECIALS)]
        return cls(list(SPECIALS) + kept)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False, **kwargs) -> list[int]:
        get = self.stoi.get
        ids = [get(tok, UNK_ID) for tok in WORD_TOKEN_RE.findall(text)]
        if add_bos:
            ids = [BOS_ID] + ids
        if add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            i = int(i)
            if i == EOS_ID:
                break
            if i in (PAD_ID, BOS_ID):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else "<unk>")
        return " ".join(out)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"type": "word", "itos": self.itos}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )


def load_tokenizer(path: str | Path) -> BaseTokenizer:
    p = Path(path)
    if p.suffix == ".model":
        model_type = "unigram" if "unigram" in p.stem.lower() else "bpe"
        return SentencePieceTokenizer(p, model_type=model_type)
    data = json.loads(p.read_text(encoding="utf-8"))
    if data["type"] == "char":
        return CharTokenizer(data["itos"])
    if data["type"] == "word":
        return WordTokenizer(data["itos"])
    raise ValueError(f"Unknown tokenizer type in {p}: {data.get('type')}")
