"""
Pre-Norm Encoder-Decoder Transformer with tied shared embeddings, sinusoidal
positional encoding, batched greedy decoding, and batched beam search.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab_size: int
    pad_id: int = 0
    d_model: int = 512
    n_heads: int = 8
    d_ff: int = 2048
    enc_layers: int = 6
    dec_layers: int = 4
    dropout: float = 0.1
    max_pos: int = 2048

    def to_dict(self) -> dict:
        return asdict(self)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return self.dropout(x + self.pe[:, :seq_len].to(x.dtype))


class Seq2SeqTransformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.pad_id = cfg.pad_id
        self.scale = math.sqrt(cfg.d_model)

        # Shared token embedding tied with LM head
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.pos_enc = SinusoidalPositionalEncoding(cfg.d_model, max_len=cfg.max_pos, dropout=cfg.dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg.enc_layers,
            norm=nn.LayerNorm(cfg.d_model),
            enable_nested_tensor=False,
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            dec_layer,
            num_layers=cfg.dec_layers,
            norm=nn.LayerNorm(cfg.d_model),
        )

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Tie output projection weights to shared token embeddings
        self.lm_head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.d_model ** -0.5)
        if self.pad_id is not None:
            with torch.no_grad():
                self.embed.weight[self.pad_id].zero_()
        for name, p in self.named_parameters():
            if "embed" in name or "lm_head" in name:
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    @staticmethod
    def _causal_mask(sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(sz, sz, device=device, dtype=torch.bool), diagonal=1)

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids.eq(self.pad_id)
        x = self.pos_enc(self.embed(src_ids) * self.scale)
        memory = self.encoder(x, src_key_padding_mask=src_pad_mask)
        return memory, src_pad_mask

    def decode_hidden(
        self,
        tgt_in_ids: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        tgt_pad_mask = tgt_in_ids.eq(self.pad_id)
        tgt_mask = self._causal_mask(tgt_in_ids.size(1), tgt_in_ids.device)
        y = self.pos_enc(self.embed(tgt_in_ids) * self.scale)
        return self.decoder(
            y,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )

    def decode(
        self,
        tgt_in_ids: torch.Tensor,
        memory: torch.Tensor,
        src_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(self.decode_hidden(tgt_in_ids, memory, src_pad_mask))

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory, src_pad_mask = self.encode(src_ids)
        return self.decode(tgt_in_ids, memory, src_pad_mask)

    @torch.no_grad()
    def greedy_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int = 384,
    ) -> list[list[int]]:
        self.eval()
        device = src_ids.device
        B = src_ids.size(0)
        memory, src_pad_mask = self.encode(src_ids)

        ys = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_new_tokens):
            hidden = self.decode_hidden(ys, memory, src_pad_mask)
            next_tok = self.lm_head(hidden[:, -1, :]).argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            ys = torch.cat([ys, next_tok.unsqueeze(1)], dim=1)
            finished |= next_tok.eq(eos_id)
            if finished.all():
                break

        return ys[:, 1:].tolist()

    @torch.no_grad()
    def beam_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        beam_size: int = 4,
        max_new_tokens: int = 384,
        length_penalty: float = 0.6,
    ) -> list[list[int]]:
        if beam_size <= 1:
            return self.greedy_decode(src_ids, bos_id=bos_id, eos_id=eos_id, max_new_tokens=max_new_tokens)

        self.eval()
        device = src_ids.device
        B = src_ids.size(0)
        K = beam_size
        V = self.cfg.vocab_size

        memory, src_pad_mask = self.encode(src_ids)
        # Expand encoder memory to (B*K, S, D)
        memory = memory.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, memory.size(1), memory.size(2))
        src_pad_mask = src_pad_mask.unsqueeze(1).expand(B, K, -1).reshape(B * K, src_pad_mask.size(1))

        ys = torch.full((B * K, 1), bos_id, dtype=torch.long, device=device)
        scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
        scores[:, 0] = 0.0
        finished = torch.zeros((B, K), dtype=torch.bool, device=device)
        lengths = torch.ones((B, K), dtype=torch.long, device=device)

        for _ in range(max_new_tokens):
            hidden = self.decode_hidden(ys, memory, src_pad_mask)
            logits = self.lm_head(hidden[:, -1, :])  # (B*K, V)
            log_probs = F.log_softmax(logits.float(), dim=-1).view(B, K, V)

            # Prevent finished beams from adding more cost (force PAD with 0 log-prob)
            if finished.any():
                log_probs = log_probs.masked_fill(finished.unsqueeze(-1), -1e9)
                pad_mask = finished.unsqueeze(-1) & (torch.arange(V, device=device).view(1, 1, V) == self.pad_id)
                log_probs = log_probs.masked_fill(pad_mask, 0.0)

            cand_scores = scores.unsqueeze(-1) + log_probs  # (B, K, V)
            cand_scores_flat = cand_scores.view(B, K * V)
            top_scores, top_idx = cand_scores_flat.topk(K, dim=-1)  # (B, K)

            beam_idx = top_idx // V  # (B, K)
            tok_idx = top_idx % V    # (B, K)

            # Gather previous sequences
            base = (torch.arange(B, device=device) * K).unsqueeze(1)
            gather_idx = (base + beam_idx).view(-1)
            ys = torch.cat([ys[gather_idx], tok_idx.view(-1, 1)], dim=1)

            prev_finished = finished.gather(1, beam_idx)
            prev_lengths = lengths.gather(1, beam_idx)
            lengths = prev_lengths + (~prev_finished).long()
            finished = prev_finished | tok_idx.eq(eos_id)
            scores = top_scores

            if finished.all():
                break

        # Length-penalized reranking: ((5 + len) / 6) ** alpha
        lp = ((5.0 + lengths.float()) / 6.0) ** length_penalty
        final_scores = scores / lp
        best_beam = final_scores.argmax(dim=-1)  # (B,)

        ys = ys.view(B, K, -1)
        out = [ys[b, best_beam[b], 1:].tolist() for b in range(B)]
        return out
