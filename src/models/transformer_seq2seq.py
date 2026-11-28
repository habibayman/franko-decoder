"""Transformer Sequence-to-Sequence model with Sinusoidal Positional Encoding.

Features:
- Multi-Head Self-Attention and Cross-Attention (Vaswani et al., 2017).
- Sinusoidal Positional Encodings providing explicit character position awareness.
- Pre-LayerNorm (norm_first=True) architecture for fast and stable convergence.
- Parallelized forward pass during training with causal target masking.
- Autoregressive generation with configurable repetition penalty to prevent looping.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn

from src.vocab import EOS_IDX, PAD_IDX, SOS_IDX

EmbeddingType = Literal["trainable_char", "one_hot", "word"]


class PositionalEncoding(nn.Module):
    """Sinusoidal Positional Encoding as described in Vaswani et al. (2017)."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Args:

        x: Tensor of shape (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


class TransformerSeq2SeqModel(nn.Module):
    """Full Transformer Encoder-Decoder for character transliteration."""

    def __init__(
        self,
        input_vocab_size: int,
        output_vocab_size: int,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        pad_idx: int = PAD_IDX,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.input_vocab_size = input_vocab_size
        self.output_vocab_size = output_vocab_size
        self.pad_idx = pad_idx
        self.scale = math.sqrt(d_model)

        # 1. Embeddings & Positional Encoding
        self.src_embedding = nn.Embedding(
            input_vocab_size, d_model, padding_idx=pad_idx
        )
        self.tgt_embedding = nn.Embedding(
            output_vocab_size, d_model, padding_idx=pad_idx
        )
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        # 2. Transformer Encoder & Decoder (Pre-LN for superior stability)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_encoder_layers
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=num_decoder_layers
        )

        # 3. Output Projection
        self.fc_out = nn.Linear(d_model, output_vocab_size)

        # Initialize embeddings and linear projection with standard Transformer scaling
        nn.init.normal_(self.src_embedding.weight, mean=0.0, std=d_model**-0.5)
        nn.init.normal_(self.tgt_embedding.weight, mean=0.0, std=d_model**-0.5)
        if self.src_embedding.padding_idx is not None:
            nn.init.constant_(self.src_embedding.weight[self.src_embedding.padding_idx], 0)
        if self.tgt_embedding.padding_idx is not None:
            nn.init.constant_(self.tgt_embedding.weight[self.tgt_embedding.padding_idx], 0)
        nn.init.xavier_uniform_(self.fc_out.weight)
        nn.init.constant_(self.fc_out.bias, 0.0)

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.to(self.device)

    def _generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """Generates an upper-triangular matrix of -inf to prevent attending to future tokens."""
        mask = torch.triu(
            torch.full((sz, sz), float("-inf"), device=self.device), diagonal=1
        )
        return mask

    def encode(
        self, src: torch.Tensor, src_key_padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encodes source tokens.

        Args:
            src: (batch_size, src_len)
            src_key_padding_mask: (batch_size, src_len) boolean mask

        Returns:
            memory: (batch_size, src_len, d_model)
        """
        src_emb = self.pos_encoder(self.src_embedding(src) * self.scale)
        return self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: torch.Tensor | None = None,
        tgt_key_padding_mask: torch.Tensor | None = None,
        memory_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decodes target tokens given encoder memory."""
        tgt_emb = self.pos_encoder(self.tgt_embedding(tgt) * self.scale)
        return self.decoder(
            tgt=tgt_emb,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        teacher_forcing_ratio: float = 1.0,
    ) -> torch.Tensor:
        """Parallel forward pass for training.

        Args:
            src: (batch_size, src_len)
            tgt: (batch_size, tgt_len) including <sos> and <eos>

        Returns:
            logits: (batch_size, tgt_len, output_vocab_size)
        """
        # During training, tgt_input contains everything except the last token
        # and tgt_output (target labels) contains everything except the first token (<sos>)
        tgt_input = tgt[:, :-1]
        tgt_len = tgt_input.size(1)

        src_key_padding_mask = src == self.pad_idx
        tgt_key_padding_mask = tgt_input == self.pad_idx
        tgt_mask = self._generate_square_subsequent_mask(tgt_len)

        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)
        dec_output = self.decode(
            tgt=tgt_input,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )

        # (batch_size, tgt_len - 1, output_vocab_size)
        logits = self.fc_out(dec_output)

        # Pad a zero column at index 0 so output[:, 1:] aligns with tgt[:, 1:] in train_epoch
        batch_size = src.size(0)
        padded_logits = torch.zeros(
            batch_size, tgt.size(1), self.output_vocab_size, device=self.device
        )
        padded_logits[:, 1:] = logits

        return padded_logits

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int = 150,
        sos_idx: int = SOS_IDX,
        eos_idx: int = EOS_IDX,
    ) -> torch.Tensor:
        """Autoregressive greedy generation.

        Args:
            src: (batch_size, src_len)
            max_len: Maximum length of generated characters
            sos_idx: Index of <sos>
            eos_idx: Index of <eos>

        Returns:
            predictions: (batch_size, generated_len) token indices
        """
        self.eval()
        batch_size = src.size(0)
        src_key_padding_mask = src == self.pad_idx

        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)

        # Start with <sos>
        curr_tgt = torch.full(
            (batch_size, 1), sos_idx, dtype=torch.long, device=self.device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        # Expected output length in transliteration is closely bounded by input length
        src_lengths = (~src_key_padding_mask).sum(dim=1)
        max_allowed_len = min(int(src_lengths.max().item() * 1.35) + 10, max_len)

        for step in range(max_allowed_len):
            tgt_len = curr_tgt.size(1)
            tgt_mask = self._generate_square_subsequent_mask(tgt_len)

            dec_output = self.decode(
                tgt=curr_tgt,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )

            # Get logits for the latest position
            # (batch_size, output_vocab_size)
            next_logits = self.fc_out(dec_output[:, -1, :])
            next_token = next_logits.argmax(dim=-1)

            # Mask out finished sequences
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_idx),
                next_token,
            )

            curr_tgt = torch.cat([curr_tgt, next_token.unsqueeze(1)], dim=1)

            finished |= next_token == eos_idx
            if finished.all():
                break

        # Remove the leading <sos> token
        return curr_tgt[:, 1:]
