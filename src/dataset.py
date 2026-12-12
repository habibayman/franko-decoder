"""
Streaming, memory-safe, length-bucketed token-batching dataset over
data/train_lines.jsonl with on-the-fly tashkeel/tatweel stripping and
BPE-dropout / Unigram subword regularization.
"""
from __future__ import annotations

import json
import random
from typing import Iterator

import torch
from torch.utils.data import IterableDataset

from src.preprocessing import clean_tgt_line
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID, BaseTokenizer


def pad_batch(seqs: list[list[int]], pad_id: int = PAD_ID) -> torch.Tensor:
    max_len = max(len(s) for s in seqs)
    out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


class StreamingBucketedDataset(IterableDataset):
    """
    Streams train_lines.jsonl, tokenizes on the fly (with optional BPE-dropout /
    Unigram subword regularization), buffers `bucket_buffer` pairs, sorts by
    length, and yields dynamic batches up to `max_tokens` (src + tgt padded tokens).
    """

    def __init__(
        self,
        jsonl_path: str,
        tokenizer: BaseTokenizer,
        max_tokens: int = 4096,
        max_seq_len: int = 384,
        sampling_alpha: float = 0.1,
        sample_target: bool = False,
        bucket_buffer: int = 4096,
        max_lines: int | None = None,
        seed: int = 42,
        keep_tashkeel: bool = False,
        reverse_target: bool = False,
    ):
        super().__init__()
        self.jsonl_path = jsonl_path
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.max_seq_len = max_seq_len
        self.sampling_alpha = sampling_alpha
        self.sample_target = sample_target
        self.bucket_buffer = bucket_buffer
        self.max_lines = max_lines
        self.seed = seed
        self.keep_tashkeel = keep_tashkeel
        self.reverse_target = reverse_target
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _encode_pair(self, src: str, tgt: str) -> tuple[list[int], list[int]] | None:
        use_sampling = self.sampling_alpha > 0.0
        src_ids = self.tokenizer.encode(
            src,
            add_bos=False,
            add_eos=True,
            sampling=use_sampling,
            alpha=self.sampling_alpha,
        )
        tgt_clean = tgt.replace("\r", "").strip() if self.keep_tashkeel else clean_tgt_line(tgt)
        tgt_ids = self.tokenizer.encode(
            tgt_clean,
            add_bos=True,
            add_eos=True,
            sampling=(use_sampling and self.sample_target),
            alpha=self.sampling_alpha,
        )
        if len(src_ids) < 2 or len(tgt_ids) < 3:
            return None
        if len(src_ids) > self.max_seq_len or len(tgt_ids) > self.max_seq_len:
            return None
        if self.reverse_target:
            tgt_ids = [tgt_ids[0]] + tgt_ids[1:-1][::-1] + [tgt_ids[-1]]
        return src_ids, tgt_ids

    def _yield_batches(self, buf: list[tuple[list[int], list[int]]], rng: random.Random):
        # Sort by (src_len, tgt_len) with tiny jitter so batches vary across epochs
        buf.sort(key=lambda x: len(x[0]) + len(x[1]) + rng.randint(-3, 3))
        batches: list[list[tuple[list[int], list[int]]]] = []
        cur: list[tuple[list[int], list[int]]] = []
        cur_max_s = 0
        cur_max_t = 0

        for item in buf:
            ls, lt = len(item[0]), len(item[1])
            new_max_s = max(cur_max_s, ls)
            new_max_t = max(cur_max_t, lt)
            cost = (len(cur) + 1) * (new_max_s + new_max_t)
            if cur and cost > self.max_tokens:
                batches.append(cur)
                cur = [item]
                cur_max_s, cur_max_t = ls, lt
            else:
                cur.append(item)
                cur_max_s, cur_max_t = new_max_s, new_max_t
        if cur:
            batches.append(cur)

        rng.shuffle(batches)
        for batch in batches:
            src_batch = pad_batch([x[0] for x in batch], PAD_ID)
            tgt_batch = pad_batch([x[1] for x in batch], PAD_ID)
            yield src_batch, tgt_batch

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        rng = random.Random(self.seed + self.epoch * 1009)
        buf: list[tuple[list[int], list[int]]] = []
        seen = 0

        with open(self.jsonl_path, encoding="utf-8") as f:
            for raw in f:
                if self.max_lines is not None and seen >= self.max_lines:
                    break
                seen += 1
                rec = json.loads(raw)
                pair = self._encode_pair(rec["src"], rec["tgt"])
                if pair is None:
                    continue
                buf.append(pair)
                if len(buf) >= self.bucket_buffer:
                    yield from self._yield_batches(buf, rng)
                    buf.clear()

        if buf:
            yield from self._yield_batches(buf, rng)
