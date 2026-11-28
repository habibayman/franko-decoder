"""Bidirectional LSTM Sequence-to-Sequence with Bahdanau Additive Attention.

Model 2: Attention-based Seq2Seq transliteration architecture.
Optimized for memory efficiency via pre-projected encoder representations.
"""

from __future__ import annotations

import random
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.vocab import PAD_IDX, SOS_IDX, EOS_IDX

EmbeddingType = Literal["trainable_char", "one_hot", "word"]


class BahdanauAttention(nn.Module):
    """Additive Attention (Bahdanau et al., 2014) with pre-projected encoder states.

    score(s_{t-1}, h_i) = v^T tanh(W_s * s_{t-1} + W_h * h_i)
    """

    def __init__(self, hidden_dim: int, enc_hidden_dim: int) -> None:
        super().__init__()
        self.w_s = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_h = nn.Linear(enc_hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        projected_enc: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes attention weights over encoder outputs.

        Args:
            decoder_hidden: (batch_size, hidden_dim) - current decoder state.
            projected_enc: (batch_size, src_len, hidden_dim) - precomputed W_h * h_i.
            mask: (batch_size, src_len) boolean mask where True indicates padding.

        Returns:
            attention_weights: (batch_size, src_len) normalized distribution.
        """
        # s: (batch_size, 1, hidden_dim)
        s = self.w_s(decoder_hidden).unsqueeze(1)
        # energy: (batch_size, src_len, hidden_dim)
        energy = torch.tanh(s + projected_enc)
        # scores: (batch_size, src_len)
        scores = self.v(energy).squeeze(2)

        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)

        return F.softmax(scores, dim=1)


class AttentionEncoder(nn.Module):
    """Bidirectional LSTM Encoder for Attention Seq2Seq."""

    def __init__(
        self,
        input_vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        embedding_type: EmbeddingType = "trainable_char",
    ) -> None:
        super().__init__()
        self.input_vocab_size = input_vocab_size
        self.hidden_dim = hidden_dim
        self.embedding_type = embedding_type
        self.num_layers = num_layers

        if embedding_type == "one_hot":
            self.embedding = None
            rnn_input_dim = input_vocab_size
        else:
            self.embedding = nn.Embedding(
                num_embeddings=input_vocab_size,
                embedding_dim=embed_dim,
                padding_idx=PAD_IDX,
            )
            rnn_input_dim = embed_dim

        self.lstm = nn.LSTM(
            input_size=rnn_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.embedding_type == "one_hot":
            embedded = F.one_hot(src, num_classes=self.input_vocab_size).float()
        else:
            embedded = self.embedding(src)

        embedded = self.dropout(embedded)
        outputs, (hidden, cell) = self.lstm(embedded)

        h_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
        c_cat = torch.cat([cell[-2], cell[-1]], dim=1)

        dec_h0 = torch.tanh(self.fc_hidden(h_cat))
        dec_c0 = torch.tanh(self.fc_cell(c_cat))

        return outputs, dec_h0, dec_c0


class AttentionDecoder(nn.Module):
    """LSTM Decoder with Bahdanau Attention."""

    def __init__(
        self,
        output_vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        encoder_hidden_dim: int = 512,  # 2 * hidden_dim for bidirectional
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.output_vocab_size = output_vocab_size
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(
            num_embeddings=output_vocab_size,
            embedding_dim=embed_dim,
            padding_idx=PAD_IDX,
        )

        self.attention = BahdanauAttention(hidden_dim, encoder_hidden_dim)

        self.lstm_cell = nn.LSTMCell(
            input_size=embed_dim + encoder_hidden_dim,
            hidden_size=hidden_dim,
        )

        self.fc_out = nn.Linear(
            hidden_dim + encoder_hidden_dim + embed_dim,
            output_vocab_size,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        projected_enc: torch.Tensor,
        src_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        embedded = self.dropout(self.embedding(input_token))

        # 1. Compute attention weights using pre-projected encoder outputs
        attn_weights = self.attention(hidden, projected_enc, mask=src_mask)

        # 2. Context vector c = sum(alpha_i * h_i)
        # Using elementwise multiplication + sum avoids Triton bmm on systems without /sbin/ldconfig
        context = (attn_weights.unsqueeze(2) * encoder_outputs).sum(dim=1)

        # 3. Update LSTMCell
        lstm_input = torch.cat([embedded, context], dim=1)
        hidden, cell = self.lstm_cell(lstm_input, (hidden, cell))

        # 4. Output projection
        out_input = torch.cat([hidden, context, embedded], dim=1)
        prediction = self.fc_out(self.dropout(out_input))

        return prediction, hidden, cell, attn_weights


class AttentionSeq2SeqModel(nn.Module):
    """Full Bidirectional LSTM + Bahdanau Attention Seq2Seq Model."""

    def __init__(
        self,
        encoder: AttentionEncoder,
        decoder: AttentionDecoder,
        pad_idx: int = PAD_IDX,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_idx = pad_idx
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.to(self.device)

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        output_vocab_size = self.decoder.output_vocab_size

        outputs = torch.zeros(
            batch_size, tgt_len, output_vocab_size, device=self.device
        )

        src_mask = src == self.pad_idx

        # Encode
        encoder_outputs, hidden, cell = self.encoder(src)

        # Precompute projected encoder states ONCE for all decoder time steps
        projected_enc = self.decoder.attention.w_h(encoder_outputs)

        input_token = tgt[:, 0]

        for t in range(1, tgt_len):
            prediction, hidden, cell, _ = self.decoder(
                input_token=input_token,
                hidden=hidden,
                cell=cell,
                encoder_outputs=encoder_outputs,
                projected_enc=projected_enc,
                src_mask=src_mask,
            )
            outputs[:, t] = prediction

            teacher_force = random.random() < teacher_forcing_ratio
            top1 = prediction.argmax(dim=1)
            input_token = tgt[:, t] if teacher_force else top1

        return outputs

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 250,
        sos_idx: int = SOS_IDX,
        eos_idx: int = EOS_IDX,
    ) -> torch.Tensor:
        self.eval()
        batch_size = src.size(0)
        src_mask = src == self.pad_idx

        encoder_outputs, hidden, cell = self.encoder(src)
        projected_enc = self.decoder.attention.w_h(encoder_outputs)

        input_token = torch.full(
            (batch_size,), sos_idx, dtype=torch.long, device=self.device
        )
        predictions = []
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        for _ in range(max_len):
            prediction, hidden, cell, _ = self.decoder(
                input_token=input_token,
                hidden=hidden,
                cell=cell,
                encoder_outputs=encoder_outputs,
                projected_enc=projected_enc,
                src_mask=src_mask,
            )
            top1 = prediction.argmax(dim=1)
            predictions.append(top1.unsqueeze(1))

            finished |= top1 == eos_idx
            if finished.all():
                break

            input_token = top1

        if predictions:
            return torch.cat(predictions, dim=1)
        return torch.empty((batch_size, 0), dtype=torch.long, device=self.device)
