"""Model registry and size presets for franko-decoder."""
from __future__ import annotations

import torch.nn as nn

from src.models.transformer import Seq2SeqTransformer, TransformerConfig
from src.models.transformer_v2 import Seq2SeqTransformerV2, TransformerV2Config

AVAILABLE_MODELS: tuple[str, ...] = ("transformer", "transformer_v2")

TRANSFORMER_PRESETS: dict[str, dict] = {
    "small": dict(d_model=256, n_heads=4, d_ff=1024, enc_layers=4, dec_layers=3, dropout=0.1),
    "base": dict(d_model=512, n_heads=8, d_ff=2048, enc_layers=6, dec_layers=4, dropout=0.1),
    "large": dict(d_model=768, n_heads=12, d_ff=3072, enc_layers=6, dec_layers=6, dropout=0.1),
}

# Encoder-heavy presets with SwiGLU (~2.75x d_model, rounded to 64) + RoPE + RMSNorm + KV-cache
TRANSFORMER_V2_PRESETS: dict[str, dict] = {
    "small": dict(d_model=256, n_heads=4, d_ff=704, enc_layers=6, dec_layers=3, dropout=0.1),
    "medium": dict(d_model=384, n_heads=6, d_ff=1024, enc_layers=6, dec_layers=3, dropout=0.1),
    "base": dict(d_model=512, n_heads=8, d_ff=1408, enc_layers=8, dec_layers=4, dropout=0.1),
    "large": dict(d_model=768, n_heads=12, d_ff=2048, enc_layers=8, dec_layers=6, dropout=0.1),
}


def build_model(
    model_name: str,
    size: str,
    vocab_size: int,
    pad_id: int = 0,
    dropout: float | None = None,
) -> nn.Module:
    model_name = model_name.lower()
    size = size.lower()
    if model_name == "transformer":
        if size not in TRANSFORMER_PRESETS:
            raise ValueError(f"Unknown transformer size '{size}'. Choose from {list(TRANSFORMER_PRESETS)}")
        kw = dict(TRANSFORMER_PRESETS[size])
        if dropout is not None:
            kw["dropout"] = dropout
        cfg = TransformerConfig(vocab_size=vocab_size, pad_id=pad_id, **kw)
        return Seq2SeqTransformer(cfg)
    if model_name == "transformer_v2":
        if size not in TRANSFORMER_V2_PRESETS:
            raise ValueError(f"Unknown transformer_v2 size '{size}'. Choose from {list(TRANSFORMER_V2_PRESETS)}")
        kw = dict(TRANSFORMER_V2_PRESETS[size])
        if dropout is not None:
            kw["dropout"] = dropout
        cfg = TransformerV2Config(vocab_size=vocab_size, pad_id=pad_id, **kw)
        return Seq2SeqTransformerV2(cfg)
    raise ValueError(f"Unknown model '{model_name}'. Available: {list(AVAILABLE_MODELS)}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
