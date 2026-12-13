"""
Non-autoregressive BiLSTM-CTC character transliteration model.
Matches the 3-layer bidirectional LSTM + 2x upsampling CTC head design
from feat/bidir-ensemble for monotonic alignment and repetition-loop defense.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class BiLSTMCTCConfig:
    vocab_size: int
    pad_id: int = 0
    emb_dim: int = 128
    hidden_dim: int = 320
    num_layers: int = 3
    dropout: float = 0.2
    upsample: int = 2
    arch: str = "bilstm_ctc"

    def to_dict(self) -> dict:
        return asdict(self)


class BiLSTMCTC(nn.Module):
    """
    3-layer BiLSTM encoder with 2x temporal upsampling head trained with CTC loss.
    Blank token ID is `pad_id` (0).
    """

    def __init__(self, cfg: BiLSTMCTCConfig):
        super().__init__()
        self.cfg = cfg
        self.pad_id = cfg.pad_id
        self.upsample = cfg.upsample
        self.vocab_size = cfg.vocab_size

        self.embed = nn.Embedding(cfg.vocab_size, cfg.emb_dim, padding_idx=cfg.pad_id)
        self.drop = nn.Dropout(cfg.dropout)
        self.encoder = nn.LSTM(
            cfg.emb_dim,
            cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(2 * cfg.hidden_dim, cfg.upsample * cfg.vocab_size)

    def logprobs(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (log_probs [B, T*UP, V], in_lens [B]) in FP32 for CTC stability."""
        mask = src_ids.ne(self.pad_id)
        lens = mask.sum(dim=1).clamp(min=1)
        x = self.drop(self.embed(src_ids))
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lens.cpu(), batch_first=True, enforce_sorted=False
        )
        h, _ = self.encoder(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=src_ids.size(1))
        logits = self.proj(self.drop(h)).view(
            src_ids.size(0), src_ids.size(1) * self.upsample, self.vocab_size
        )
        return F.log_softmax(logits.float(), dim=-1), lens * self.upsample

    def ctc_loss(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
        """Compute mean CTC loss over a batch (drops BOS and maps EOS -> blank/PAD)."""
        lp, in_lens = self.logprobs(src_ids)
        y = tgt_ids[:, 1:].masked_fill(tgt_ids[:, 1:].eq(eos_id), self.pad_id)
        tgt_lens = y.ne(self.pad_id).sum(dim=1)
        return F.ctc_loss(
            lp.transpose(0, 1),
            y,
            in_lens,
            tgt_lens,
            blank=self.pad_id,
            reduction="mean",
            zero_infinity=True,
        )

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 384,
    ) -> list[list[int]]:
        self.eval()
        lp, lens = self.logprobs(src_ids)
        best = lp.argmax(dim=-1).tolist()
        out_batch: list[list[int]] = []
        for seq, length in zip(best, lens.tolist()):
            collapsed: list[int] = []
            prev = None
            for tok in seq[:length]:
                if tok != prev and tok != self.pad_id and tok != bos_id and tok != eos_id:
                    collapsed.append(tok)
                prev = tok
            out_batch.append(collapsed[:max_new_tokens] + [eos_id])
        return out_batch

    @torch.no_grad()
    def beam_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        beam_size: int = 1,
        max_new_tokens: int = 384,
        length_penalty: float = 0.6,
        return_nbest: bool = False,
    ) -> list[list[int]] | list[list[tuple[float, list[int]]]]:
        greedy = self.greedy_decode(src_ids, bos_id=bos_id, eos_id=eos_id, max_new_tokens=max_new_tokens)
        if return_nbest:
            return [[(0.0, seq)] for seq in greedy]
        return greedy
