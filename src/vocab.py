"""Vocabulary management for Character-level and Word-level tokenization."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

# Reserved special tokens
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]

PAD_IDX = 0
UNK_IDX = 1
SOS_IDX = 2
EOS_IDX = 3


class BaseVocab:
    """Base vocabulary class mapping tokens to integers and vice versa."""

    def __init__(self, token_to_idx: dict[str, int] | None = None) -> None:
        if token_to_idx is None:
            self.token_to_idx = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
            self.idx_to_token = {idx: tok for idx, tok in enumerate(SPECIAL_TOKENS)}
        else:
            self.token_to_idx = dict(token_to_idx)
            self.idx_to_token = {idx: tok for tok, idx in self.token_to_idx.items()}

    def __len__(self) -> int:
        return len(self.token_to_idx)

    def __contains__(self, token: str) -> bool:
        return token in self.token_to_idx

    @property
    def pad_idx(self) -> int:
        return PAD_IDX

    @property
    def unk_idx(self) -> int:
        return UNK_IDX

    @property
    def sos_idx(self) -> int:
        return SOS_IDX

    @property
    def eos_idx(self) -> int:
        return EOS_IDX

    def add_token(self, token: str) -> int:
        if token not in self.token_to_idx:
            idx = len(self.token_to_idx)
            self.token_to_idx[token] = idx
            self.idx_to_token[idx] = token
            return idx
        return self.token_to_idx[token]

    def encode(
        self, tokens: Sequence[str], add_sos: bool = False, add_eos: bool = False
    ) -> list[int]:
        encoded = [self.token_to_idx.get(t, UNK_IDX) for t in tokens]
        if add_sos:
            encoded.insert(0, SOS_IDX)
        if add_eos:
            encoded.append(EOS_IDX)
        return encoded

    def decode(
        self, indices: Sequence[int], remove_special: bool = True
    ) -> list[str]:
        tokens = []
        for idx in indices:
            idx_int = int(idx)
            if remove_special and idx_int in (PAD_IDX, SOS_IDX):
                continue
            if remove_special and idx_int == EOS_IDX:
                break
            tokens.append(self.idx_to_token.get(idx_int, UNK_TOKEN))
        return tokens

    def save(self, filepath: str | Path) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "type": self.__class__.__name__,
                    "token_to_idx": self.token_to_idx,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, filepath: str | Path) -> BaseVocab:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls(token_to_idx=data["token_to_idx"])
        return vocab


class CharVocab(BaseVocab):
    """Character-level vocabulary."""

    @classmethod
    def build_from_texts(cls, texts: Iterable[str]) -> CharVocab:
        vocab = cls()
        counter = Counter()
        for text in texts:
            if isinstance(text, str):
                counter.update(text)
        # Sort characters for deterministic index assignment
        for char, _ in sorted(counter.items(), key=lambda x: (-x[1], x[0])):
            vocab.add_token(char)
        return vocab

    def encode_text(
        self, text: str, add_sos: bool = False, add_eos: bool = False
    ) -> list[int]:
        return self.encode(list(text), add_sos=add_sos, add_eos=add_eos)

    def decode_to_text(
        self, indices: Sequence[int], remove_special: bool = True
    ) -> str:
        tokens = self.decode(indices, remove_special=remove_special)
        return "".join(tokens)


class WordVocab(BaseVocab):
    """Word-level vocabulary with frequency threshold."""

    @classmethod
    def build_from_texts(
        cls, texts: Iterable[str], min_freq: int = 2, max_size: int = 50000
    ) -> WordVocab:
        vocab = cls()
        counter = Counter()
        for text in texts:
            if isinstance(text, str):
                counter.update(text.split())
        for word, count in counter.most_common(max_size):
            if count >= min_freq:
                vocab.add_token(word)
        return vocab

    def encode_text(
        self, text: str, add_sos: bool = False, add_eos: bool = False
    ) -> list[int]:
        return self.encode(text.split(), add_sos=add_sos, add_eos=add_eos)

    def decode_to_text(
        self, indices: Sequence[int], remove_special: bool = True
    ) -> str:
        tokens = self.decode(indices, remove_special=remove_special)
        return " ".join(tokens)
