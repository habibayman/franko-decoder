"""PyTorch Dataset and DataLoader collation for Franco-to-Arabic transliteration."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.vocab import PAD_IDX, BaseVocab


class TransliterationDataset(Dataset):
    """Dataset for Franco-Arabic to Egyptian Arabic transliteration."""

    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        src_vocab: BaseVocab,
        tgt_vocab: BaseVocab,
        max_src_len: int = 250,
        max_tgt_len: int = 250,
    ) -> None:
        """Initialize the dataset.

        Args:
            pairs: List of (franco_text, egyptian_text) string pairs.
            src_vocab: Vocabulary for Franco text (CharVocab or WordVocab).
            tgt_vocab: Vocabulary for Egyptian text (CharVocab or WordVocab).
            max_src_len: Maximum length for source sequences (tokens/chars).
            max_tgt_len: Maximum length for target sequences (tokens/chars).
        """
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

        self.samples: list[tuple[list[int], list[int], str, str]] = []

        for src_text, tgt_text in pairs:
            if not src_text or not tgt_text:
                continue

            # Encode source and target
            if hasattr(src_vocab, "encode_text"):
                src_ids = src_vocab.encode_text(
                    src_text, add_sos=False, add_eos=True
                )
            else:
                src_ids = src_vocab.encode(
                    list(src_text), add_sos=False, add_eos=True
                )

            if hasattr(tgt_vocab, "encode_text"):
                tgt_ids = tgt_vocab.encode_text(
                    tgt_text, add_sos=True, add_eos=True
                )
            else:
                tgt_ids = tgt_vocab.encode(
                    list(tgt_text), add_sos=True, add_eos=True
                )

            # Truncate if exceeds maximum length
            if len(src_ids) > max_src_len:
                src_ids = src_ids[: max_src_len - 1] + [src_vocab.eos_idx]
            if len(tgt_ids) > max_tgt_len:
                tgt_ids = tgt_ids[: max_tgt_len - 1] + [tgt_vocab.eos_idx]

            self.samples.append((
                src_ids,
                tgt_ids,
                src_text,
                tgt_text,
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        src_ids, tgt_ids, src_text, tgt_text = self.samples[index]
        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long),
            src_text,
            tgt_text,
        )

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        src_vocab: BaseVocab,
        tgt_vocab: BaseVocab,
        franco_col: str = "Franco",
        egyptian_col: str = "Egyptian",
        split_lines: bool = True,
        filter_mismatched: bool = True,
        max_src_len: int = 250,
        max_tgt_len: int = 250,
    ) -> TransliterationDataset:
        """Constructs a dataset from a DataFrame, unpacking matching multi-line text."""
        pairs: list[tuple[str, str]] = []

        f_vals = df[franco_col].fillna("").astype(str).tolist() if franco_col in df.columns else []
        e_vals = df[egyptian_col].fillna("").astype(str).tolist() if egyptian_col in df.columns else []

        for f_text, e_text in zip(f_vals, e_vals):
            if not f_text.strip() or not e_text.strip():
                continue

            if split_lines and ("\n" in f_text or "\n" in e_text):
                f_lines = [l.strip() for l in f_text.split("\n") if l.strip()]
                e_lines = [l.strip() for l in e_text.split("\n") if l.strip()]

                # If line counts match, extract individual sentence pairs
                if len(f_lines) == len(e_lines):
                    for fl, el in zip(f_lines, e_lines):
                        if fl and el and len(fl) <= max_src_len and len(el) <= max_tgt_len:
                            pairs.append((fl, el))
                    continue
                elif filter_mismatched:
                    # Drop mismatched multi-line text to avoid desynchronization
                    continue

            # Single line text
            if not filter_mismatched or (len(f_text) <= max_src_len and len(e_text) <= max_tgt_len):
                pairs.append((f_text.strip(), e_text.strip()))

        return cls(
            pairs=pairs,
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
            max_src_len=max_src_len,
            max_tgt_len=max_tgt_len,
        )


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, str, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str], list[str]]:
    """Pads batches of variable length sequences.

    Returns:
        src_padded: Tensor of shape (batch_size, max_src_len)
        tgt_padded: Tensor of shape (batch_size, max_tgt_len)
        src_lengths: Tensor of shape (batch_size,)
        tgt_lengths: Tensor of shape (batch_size,)
        raw_srcs: List of original Franco strings
        raw_tgts: List of original Egyptian strings
    """
    src_seqs, tgt_seqs, raw_srcs, raw_tgts = zip(*batch)

    src_lengths = torch.tensor([len(s) for s in src_seqs], dtype=torch.long)
    tgt_lengths = torch.tensor([len(t) for t in tgt_seqs], dtype=torch.long)

    src_padded = pad_sequence(
        src_seqs, batch_first=True, padding_value=PAD_IDX
    )
    tgt_padded = pad_sequence(
        tgt_seqs, batch_first=True, padding_value=PAD_IDX
    )

    return src_padded, tgt_padded, src_lengths, tgt_lengths, list(raw_srcs), list(raw_tgts)
