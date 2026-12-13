"""
Modular Pre-RMSNorm Encoder-Decoder Transformer V2:
  - RMSNorm (replaces LayerNorm)
  - Rotary Positional Embeddings / RoPE on encoder & decoder self-attention
  - SwiGLU Feed-Forward Network (replaces GELU/ReLU FFN)
  - Scaled Dot-Product Attention (Flash / Memory-Efficient SDPA)
  - Incremental Self-Attention KV-Cache + Precomputed Cross-Attention KV-Cache
    for fast batched greedy and beam decoding
  - Tied shared token embeddings & LM head
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerV2Config:
    vocab_size: int
    pad_id: int = 0
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 704
    enc_layers: int = 6
    dec_layers: int = 3
    dropout: float = 0.1
    max_pos: int = 2048
    rope_theta: float = 10000.0
    arch: str = "transformer_v2"
    pos_enc: str = "rope"
    ffn: str = "swiglu"
    norm: str = "rmsnorm"

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed cos/sin rotary tables for RoPE (Llama/Gemma half-split convention)."""

    def __init__(self, head_dim: int, max_pos: int = 2048, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_pos)

    def _build_cache(self, max_pos: int) -> None:
        t = torch.arange(max_pos, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # (max_pos, head_dim // 2)
        self.register_buffer("cos_cached", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", freqs.sin()[None, None, :, :], persistent=False)

    def apply(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        # x: (B, H, T, head_dim)
        seq_len = x.size(2)
        needed = pos_offset + seq_len
        if needed > self.cos_cached.size(2):
            self._build_cache(max(needed, self.cos_cached.size(2) * 2))
        cos = self.cos_cached[:, :, pos_offset:needed, :].to(x.dtype)
        sin = self.sin_cached[:, :, pos_offset:needed, :].to(x.dtype)
        half = self.head_dim // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def project_kv(self, kv_src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = kv_src.shape
        k = self.k_proj(kv_src).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_src).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor | None = None,
        *,
        rope: RotaryEmbedding | None = None,
        pos_offset: int = 0,
        key_padding_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, Tq, _ = q_in.shape
        q = self.q_proj(q_in).view(B, Tq, self.n_heads, self.head_dim).transpose(1, 2)

        if precomputed_kv is not None:
            k, v = precomputed_kv
        else:
            src = q_in if kv_in is None else kv_in
            k, v = self.project_kv(src)
            if rope is not None:
                q = rope.apply(q, pos_offset=pos_offset)
                k = rope.apply(k, pos_offset=pos_offset)
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)
        if precomputed_kv is not None and rope is not None:
            q = rope.apply(q, pos_offset=pos_offset)

        new_cache = (k, v) if use_cache else None

        # SDPA boolean mask: True = attend, False = mask out (inverse of key_padding_mask)
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = (~key_padding_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Sk)

        drop_p = self.dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=is_causal and (attn_mask is None),
        )
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        return self.o_proj(out), new_cache


class EncoderLayerV2(nn.Module):
    def __init__(self, cfg: TransformerV2Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout)
        self.drop1 = nn.Dropout(cfg.dropout)

        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.drop2 = nn.Dropout(cfg.dropout)

    def forward(
        self, x: torch.Tensor, src_pad_mask: torch.Tensor, rope: RotaryEmbedding
    ) -> torch.Tensor:
        h, _ = self.self_attn(self.norm1(x), rope=rope, key_padding_mask=src_pad_mask)
        x = x + self.drop1(h)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x


class DecoderLayerV2(nn.Module):
    def __init__(self, cfg: TransformerV2Config):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout)
        self.drop1 = nn.Dropout(cfg.dropout)

        self.norm2 = RMSNorm(cfg.d_model)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, dropout=cfg.dropout)
        self.drop2 = nn.Dropout(cfg.dropout)

        self.norm3 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model, cfg.d_ff, dropout=cfg.dropout)
        self.drop3 = nn.Dropout(cfg.dropout)

    def forward(
        self,
        y: torch.Tensor,
        memory: torch.Tensor | None,
        src_pad_mask: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        pos_offset: int = 0,
        past_self_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_cross_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        # Full-sequence training uses causal mask; single-token cached decoding attends to all past keys
        is_causal = past_self_kv is None and y.size(1) > 1
        h, new_self_kv = self.self_attn(
            self.norm1(y),
            rope=rope,
            pos_offset=pos_offset,
            is_causal=is_causal,
            past_kv=past_self_kv,
            use_cache=use_cache,
        )
        y = y + self.drop1(h)

        # Cross-attention does NOT apply RoPE (source & target have independent lengths)
        h_cross, _ = self.cross_attn(
            self.norm2(y),
            kv_in=memory,
            key_padding_mask=src_pad_mask,
            precomputed_kv=precomputed_cross_kv,
        )
        y = y + self.drop2(h_cross)
        y = y + self.drop3(self.ffn(self.norm3(y)))
        return y, new_self_kv


class Seq2SeqTransformerV2(nn.Module):
    def __init__(self, cfg: TransformerV2Config):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.pad_id = cfg.pad_id
        self.scale = math.sqrt(cfg.d_model)

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.embed_drop = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            max_pos=cfg.max_pos,
            theta=cfg.rope_theta,
        )

        self.enc_layers = nn.ModuleList([EncoderLayerV2(cfg) for _ in range(cfg.enc_layers)])
        self.enc_norm = RMSNorm(cfg.d_model)

        self.dec_layers = nn.ModuleList([DecoderLayerV2(cfg) for _ in range(cfg.dec_layers)])
        self.dec_norm = RMSNorm(cfg.d_model)

        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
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

    def encode(self, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_pad_mask = src_ids.eq(self.pad_id)
        x = self.embed_drop(self.embed(src_ids) * self.scale)
        for layer in self.enc_layers:
            x = layer(x, src_pad_mask, self.rope)
        return self.enc_norm(x), src_pad_mask

    def precompute_cross_kv(
        self, memory: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [layer.cross_attn.project_kv(memory) for layer in self.dec_layers]

    def decode_hidden(
        self,
        tgt_in_ids: torch.Tensor,
        memory: torch.Tensor | None,
        src_pad_mask: torch.Tensor,
        *,
        pos_offset: int = 0,
        past_self_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        y = self.embed_drop(self.embed(tgt_in_ids) * self.scale)
        new_self_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for idx, layer in enumerate(self.dec_layers):
            past_kv = past_self_kvs[idx] if past_self_kvs is not None else None
            cross_kv = cross_kvs[idx] if cross_kvs is not None else None
            y, next_kv = layer(
                y,
                memory,
                src_pad_mask,
                self.rope,
                pos_offset=pos_offset,
                past_self_kv=past_kv,
                precomputed_cross_kv=cross_kv,
                use_cache=use_cache,
            )
            if use_cache and next_kv is not None:
                new_self_kvs.append(next_kv)
        return self.dec_norm(y), new_self_kvs

    def forward(self, src_ids: torch.Tensor, tgt_in_ids: torch.Tensor) -> torch.Tensor:
        memory, src_pad_mask = self.encode(src_ids)
        hidden, _ = self.decode_hidden(tgt_in_ids, memory, src_pad_mask, use_cache=False)
        return self.lm_head(hidden)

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
        cross_kvs = self.precompute_cross_kv(memory)

        cur_tok = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        out_tokens = [cur_tok]
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        past_self_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        for step in range(max_new_tokens):
            hidden, past_self_kvs = self.decode_hidden(
                cur_tok,
                None,
                src_pad_mask,
                pos_offset=step,
                past_self_kvs=past_self_kvs,
                cross_kvs=cross_kvs,
                use_cache=True,
            )
            next_tok = self.lm_head(hidden[:, -1, :]).argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_id), next_tok)
            cur_tok = next_tok.unsqueeze(1)
            out_tokens.append(cur_tok)
            finished |= next_tok.eq(eos_id)
            if finished.all():
                break

        return torch.cat(out_tokens, dim=1)[:, 1:].tolist()

    @torch.no_grad()
    def beam_decode(
        self,
        src_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        beam_size: int = 4,
        max_new_tokens: int = 384,
        length_penalty: float = 0.6,
        return_nbest: bool = False,
    ) -> list[list[int]] | list[list[tuple[float, list[int]]]]:
        if beam_size <= 1:
            greedy = self.greedy_decode(src_ids, bos_id=bos_id, eos_id=eos_id, max_new_tokens=max_new_tokens)
            if return_nbest:
                return [[(0.0, seq)] for seq in greedy]
            return greedy

        self.eval()
        device = src_ids.device
        B = src_ids.size(0)
        K = beam_size
        V = self.cfg.vocab_size

        memory, src_pad_mask = self.encode(src_ids)
        # Precompute cross K/V on (B, ...) then expand to (B*K, ...)
        base_cross_kvs = self.precompute_cross_kv(memory)
        cross_kvs = [
            (
                k.unsqueeze(1).expand(B, K, -1, -1, -1).reshape(B * K, k.size(1), k.size(2), k.size(3)),
                v.unsqueeze(1).expand(B, K, -1, -1, -1).reshape(B * K, v.size(1), v.size(2), v.size(3)),
            )
            for k, v in base_cross_kvs
        ]
        src_pad_mask = src_pad_mask.unsqueeze(1).expand(B, K, -1).reshape(B * K, src_pad_mask.size(1))

        cur_tok = torch.full((B * K, 1), bos_id, dtype=torch.long, device=device)
        ys = cur_tok
        scores = torch.full((B, K), -1e9, dtype=torch.float32, device=device)
        scores[:, 0] = 0.0
        finished = torch.zeros((B, K), dtype=torch.bool, device=device)
        lengths = torch.ones((B, K), dtype=torch.long, device=device)
        past_self_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        for step in range(max_new_tokens):
            hidden, past_self_kvs = self.decode_hidden(
                cur_tok,
                None,
                src_pad_mask,
                pos_offset=step,
                past_self_kvs=past_self_kvs,
                cross_kvs=cross_kvs,
                use_cache=True,
            )
            logits = self.lm_head(hidden[:, -1, :])  # (B*K, V)
            log_probs = F.log_softmax(logits.float(), dim=-1).view(B, K, V)

            if finished.any():
                log_probs = log_probs.masked_fill(finished.unsqueeze(-1), -1e9)
                pad_mask = finished.unsqueeze(-1) & (torch.arange(V, device=device).view(1, 1, V) == self.pad_id)
                log_probs = log_probs.masked_fill(pad_mask, 0.0)

            cand_scores = scores.unsqueeze(-1) + log_probs  # (B, K, V)
            top_scores, top_idx = cand_scores.view(B, K * V).topk(K, dim=-1)

            beam_idx = top_idx // V
            tok_idx = top_idx % V

            base = (torch.arange(B, device=device) * K).unsqueeze(1)
            gather_idx = (base + beam_idx).view(-1)

            ys = torch.cat([ys[gather_idx], tok_idx.view(-1, 1)], dim=1)
            cur_tok = tok_idx.view(-1, 1)
            # Reorder cached decoder self-attention K/V to match winning beams
            past_self_kvs = [
                (k.index_select(0, gather_idx), v.index_select(0, gather_idx))
                for k, v in past_self_kvs
            ]

            prev_finished = finished.gather(1, beam_idx)
            prev_lengths = lengths.gather(1, beam_idx)
            lengths = prev_lengths + (~prev_finished).long()
            finished = prev_finished | tok_idx.eq(eos_id)
            scores = top_scores

            if finished.all():
                break

        lp = ((5.0 + lengths.float()) / 6.0) ** length_penalty
        norm_scores = scores / lp
        ys = ys.view(B, K, -1)
        if return_nbest:
            order = norm_scores.argsort(dim=-1, descending=True)
            out: list[list[tuple[float, list[int]]]] = []
            for b in range(B):
                hyps = []
                for idx in order[b].tolist():
                    hyps.append((float(norm_scores[b, idx].item()), ys[b, idx, 1:].tolist()))
                out.append(hyps)
            return out
        best_beam = norm_scores.argmax(dim=-1)
        return [ys[b, best_beam[b], 1:].tolist() for b in range(B)]
