"""RNN-based Sequence-to-Sequence model with support for 3 embedding representations.

Supported Embedding Representations:
1. 'one_hot': Sparse one-hot encoding representation (character-level).
2. 'trainable_char': Dense trainable character embedding (nn.Embedding).
3. 'word': Dense trainable word-level embedding (nn.Embedding).

Supported Recurrent Architectures:
- 'rnn': Vanilla multi-layer Elman RNN (nonlinearity='tanh')
- 'lstm': Long Short-Term Memory network
- 'gru': Gated Recurrent Unit
"""

from __future__ import annotations

import random
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from src.vocab import EOS_IDX, PAD_IDX, SOS_IDX

EmbeddingType = Literal["one_hot", "trainable_char", "word"]
RnnType = Literal["rnn", "lstm", "gru"]


class Seq2SeqEncoder(nn.Module):
    """Encoder for Seq2Seq model with selectable embedding representations."""

    def __init__(
        self,
        input_vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        bidirectional: bool = True,
        embedding_type: EmbeddingType = "trainable_char",
        rnn_type: RnnType = "rnn",
    ) -> None:
        super().__init__()
        self.input_vocab_size = input_vocab_size
        self.embedding_type = embedding_type
        self.rnn_type = rnn_type
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.hidden_dim = hidden_dim

        # 1. Setup Feature Representation / Embedding
        if embedding_type == "one_hot":
            # Direct one-hot input or projected one-hot
            self.embedding = None
            rnn_input_dim = input_vocab_size
        elif embedding_type in ("trainable_char", "word"):
            self.embedding = nn.Embedding(
                num_embeddings=input_vocab_size,
                embedding_dim=embed_dim,
                padding_idx=PAD_IDX,
            )
            rnn_input_dim = embed_dim
        else:
            raise ValueError(f"Unknown embedding_type: {embedding_type}")

        # 2. Setup Recurrent Network
        rnn_kwargs = {
            "input_size": rnn_input_dim,
            "hidden_size": hidden_dim,
            "num_layers": num_layers,
            "batch_first": True,
            "dropout": dropout if num_layers > 1 else 0.0,
            "bidirectional": bidirectional,
        }

        if rnn_type == "rnn":
            self.rnn = nn.RNN(**rnn_kwargs, nonlinearity="tanh")
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(**rnn_kwargs)
        elif rnn_type == "gru":
            self.rnn = nn.GRU(**rnn_kwargs)
        else:
            raise ValueError(f"Unknown rnn_type: {rnn_type}")

        # Linear projection if bidirectional to match decoder hidden dimension
        if bidirectional:
            self.fc_hidden = nn.Linear(hidden_dim * 2, hidden_dim)
            if rnn_type == "lstm":
                self.fc_cell = nn.Linear(hidden_dim * 2, hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self, src: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass for Encoder.

        Args:
            src: (batch_size, src_len) integer tokens

        Returns:
            outputs: (batch_size, src_len, hidden_dim * num_directions)
            hidden: Encoder final hidden state(s)
        """
        # Feature representation transformation
        if self.embedding_type == "one_hot":
            # (batch_size, src_len, input_vocab_size)
            embedded = F.one_hot(src, num_classes=self.input_vocab_size).float()
        else:
            # (batch_size, src_len, embed_dim)
            embedded = self.embedding(src)

        embedded = self.dropout(embedded)

        # RNN Forward
        if self.rnn_type == "lstm":
            outputs, (hidden, cell) = self.rnn(embedded)
            if self.bidirectional:
                # Concatenate forward and backward final layers
                h_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
                c_cat = torch.cat([cell[-2], cell[-1]], dim=1)
                hidden = torch.tanh(self.fc_hidden(h_cat)).unsqueeze(0)
                cell = torch.tanh(self.fc_cell(c_cat)).unsqueeze(0)
                if self.num_layers > 1:
                    hidden = hidden.repeat(self.num_layers, 1, 1)
                    cell = cell.repeat(self.num_layers, 1, 1)
            return outputs, (hidden, cell)
        else:
            outputs, hidden = self.rnn(embedded)
            if self.bidirectional:
                h_cat = torch.cat([hidden[-2], hidden[-1]], dim=1)
                hidden = torch.tanh(self.fc_hidden(h_cat)).unsqueeze(0)
                if self.num_layers > 1:
                    hidden = hidden.repeat(self.num_layers, 1, 1)
            return outputs, hidden


class Seq2SeqDecoder(nn.Module):
    """Decoder for Seq2Seq model generating Arabic tokens step-by-step."""

    def __init__(
        self,
        output_vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.1,
        rnn_type: RnnType = "rnn",
    ) -> None:
        super().__init__()
        self.output_vocab_size = output_vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type

        self.embedding = nn.Embedding(
            num_embeddings=output_vocab_size,
            embedding_dim=embed_dim,
            padding_idx=PAD_IDX,
        )

        rnn_kwargs = {
            "input_size": embed_dim,
            "hidden_size": hidden_dim,
            "num_layers": num_layers,
            "batch_first": True,
            "dropout": dropout if num_layers > 1 else 0.0,
        }

        if rnn_type == "rnn":
            self.rnn = nn.RNN(**rnn_kwargs, nonlinearity="tanh")
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(**rnn_kwargs)
        elif rnn_type == "gru":
            self.rnn = nn.GRU(**rnn_kwargs)
        else:
            raise ValueError(f"Unknown rnn_type: {rnn_type}")

        self.fc_out = nn.Linear(hidden_dim, output_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[
        torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ]:
        """Forward a single decoding step.

        Args:
            input_token: (batch_size,) integer indices of current tokens
            hidden: Hidden state(s) from previous step

        Returns:
            prediction: (batch_size, output_vocab_size) logits
            hidden: Updated hidden state(s)
        """
        # (batch_size, 1)
        input_token = input_token.unsqueeze(1)
        # (batch_size, 1, embed_dim)
        embedded = self.dropout(self.embedding(input_token))

        if self.rnn_type == "lstm":
            output, (hidden, cell) = self.rnn(embedded, hidden)
            # (batch_size, output_vocab_size)
            prediction = self.fc_out(output.squeeze(1))
            return prediction, (hidden, cell)
        else:
            output, hidden = self.rnn(embedded, hidden)
            prediction = self.fc_out(output.squeeze(1))
            return prediction, hidden


class Seq2SeqModel(nn.Module):
    """Full Sequence-to-Sequence architecture with teacher forcing and greedy generation."""

    def __init__(
        self,
        encoder: Seq2SeqEncoder,
        decoder: Seq2SeqDecoder,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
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
        """Forward pass for training.

        Args:
            src: (batch_size, src_len)
            tgt: (batch_size, tgt_len) including <sos> and <eos>
            teacher_forcing_ratio: Probability of using ground truth token at next step

        Returns:
            outputs: (batch_size, tgt_len, output_vocab_size)
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        output_vocab_size = self.decoder.output_vocab_size

        # Tensor to store decoder outputs
        outputs = torch.zeros(
            batch_size, tgt_len, output_vocab_size, device=self.device
        )

        # Encode source
        _, hidden = self.encoder(src)

        # First input to decoder is the <sos> token
        input_token = tgt[:, 0]

        for t in range(1, tgt_len):
            output, hidden = self.decoder(input_token, hidden)
            outputs[:, t] = output

            # Teacher forcing
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(dim=1)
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
        """Autoregressive greedy generation for inference / evaluation.

        Args:
            src: (batch_size, src_len)
            max_len: Maximum tokens to generate
            sos_idx: Index of <sos> token
            eos_idx: Index of <eos> token

        Returns:
            predictions: (batch_size, seq_len) predicted token indices
        """
        self.eval()
        batch_size = src.size(0)

        _, hidden = self.encoder(src)

        input_token = torch.full(
            (batch_size,), sos_idx, dtype=torch.long, device=self.device
        )
        predictions = []

        finished = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

        for _ in range(max_len):
            output, hidden = self.decoder(input_token, hidden)
            top1 = output.argmax(dim=1)
            predictions.append(top1.unsqueeze(1))

            # Mark sequences that produced <eos>
            finished |= top1 == eos_idx
            if finished.all():
                break

            input_token = top1

        if predictions:
            return torch.cat(predictions, dim=1)
        return torch.empty((batch_size, 0), dtype=torch.long, device=self.device)
