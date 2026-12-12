"""
Train and benchmark all 4 tokenizers strictly on data/train_lines.jsonl
(applying clean_tgt_line() on the fly to strip tashkeel & tatweel):
  1. sp_bpe_4k.model     : Shared BPE 4k (primary first run, supports BPE-dropout)
  2. sp_unigram_4k.model : Shared Unigram 4k (supports subword regularization)
  3. char_vocab.json     : Shared character vocabulary (min_freq=20)
  4. word_vocab.json     : Shared word vocabulary (max_vocab=50,000 baseline)

Usage:
  .venv/bin/python scripts/train_tokenizers.py --train data/train_lines.jsonl --dev data/dev_docs.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing import clean_tgt_line, preprocess_src_line
from src.tokenizers import (
    BOS_ID,
    EOS_ID,
    PAD_ID,
    UNK_ID,
    WORD_TOKEN_RE,
    CharTokenizer,
    WordTokenizer,
    load_tokenizer,
)


def pct(vals: list[int], p: float) -> int:
    s = sorted(vals)
    idx = min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))
    return s[idx]


def train_sp(corpus_path: Path, model_prefix: Path, model_type: str, vocab_size: int) -> None:
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        model_type=model_type,
        vocab_size=vocab_size,
        character_coverage=0.99995,
        normalization_rule_name="identity",
        byte_fallback=True,
        split_digits=True,
        allow_whitespace_only_pieces=True,
        remove_extra_whitespaces=False,
        input_sentence_size=1_500_000,
        shuffle_input_sentence=True,
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        unk_id=UNK_ID,
        pad_piece="<pad>",
        bos_piece="<bos>",
        eos_piece="<eos>",
        unk_piece="<unk>",
        num_threads=max(1, (os.cpu_count() or 2) - 1),
    )


def benchmark_tokenizer(name: str, tok, dev_pairs: list[tuple[str, str]]) -> dict:
    src_lens, tgt_lens = [], []
    src_unks = tgt_unks = src_tot = tgt_tot = 0
    exact_rt_src = exact_rt_tgt = 0

    for s, t in dev_pairs:
        si = tok.encode(s)
        ti = tok.encode(t)
        src_lens.append(len(si))
        tgt_lens.append(len(ti))
        src_tot += len(si)
        tgt_tot += len(ti)
        src_unks += sum(1 for x in si if x == UNK_ID)
        tgt_unks += sum(1 for x in ti if x == UNK_ID)
        if tok.decode(si) == s:
            exact_rt_src += 1
        if tok.decode(ti) == t:
            exact_rt_tgt += 1

    return {
        "name": name,
        "vocab_size": tok.vocab_size,
        "src_len_p50": pct(src_lens, 50),
        "src_len_p95": pct(src_lens, 95),
        "tgt_len_p50": pct(tgt_lens, 50),
        "tgt_len_p95": pct(tgt_lens, 95),
        "src_unk_pct": round(src_unks / max(1, src_tot) * 100, 4),
        "tgt_unk_pct": round(tgt_unks / max(1, tgt_tot) * 100, 4),
        "src_roundtrip_pct": round(exact_rt_src / len(dev_pairs) * 100, 2),
        "tgt_roundtrip_pct": round(exact_rt_tgt / len(dev_pairs) * 100, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train_lines.jsonl")
    ap.add_argument("--dev", default="data/dev_docs.jsonl")
    ap.add_argument("--out-dir", default="data/tokenizers")
    ap.add_argument("--sample-lines", type=int, default=250_000,
                    help="Number of train pairs sampled for fast tokenizer training (500k joint lines)")
    ap.add_argument("--sp-vocab", type=int, default=4000)
    ap.add_argument("--keep-tashkeel", action="store_true",
                    help="Preserve Arabic tashkeel/diacritics when building tokenizers")
    ap.add_argument("--extend-char-vocab", default=None,
                    help="Optional existing char_vocab.json to extend (appends new chars at the end, preserving old IDs)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Sample train lines + accumulate char & word counts in one pass
    t0 = time.time()
    joint_txt = out_dir / "_sp_corpus.tmp.txt"
    char_counts: Counter[str] = Counter()
    word_counts: Counter[str] = Counter()

    # ~4.38M lines -> keep each line with probability ~sample_lines / 4.38M
    keep_prob = min(1.0, args.sample_lines / 4_376_728 * 1.05)
    written_pairs = 0
    print(f"Sampling ~{args.sample_lines:,} train pairs for tokenizer training...", file=sys.stderr)
    with (
        open(args.train, encoding="utf-8") as fin,
        open(joint_txt, "w", encoding="utf-8") as fout,
    ):
        for raw in fin:
            if written_pairs >= args.sample_lines:
                break
            if rng.random() > keep_prob:
                continue
            rec = json.loads(raw)
            s = rec["src"]
            t = rec["tgt"].replace("\r", "").strip() if args.keep_tashkeel else clean_tgt_line(rec["tgt"])
            fout.write(s + "\n" + t + "\n")
            char_counts.update(s)
            char_counts.update(t)
            word_counts.update(WORD_TOKEN_RE.findall(s))
            word_counts.update(WORD_TOKEN_RE.findall(t))
            written_pairs += 1

    print(f"  Sampled {written_pairs:,} pairs ({written_pairs*2:,} lines) in {time.time()-t0:.1f}s", file=sys.stderr)

    # 1. Char & Word vocabs
    if args.extend_char_vocab:
        old_data = json.loads(Path(args.extend_char_vocab).read_text(encoding="utf-8"))
        base_itos = list(old_data["itos"])
        base_set = set(base_itos)
        extra_chars = [
            ch for ch, n in sorted(char_counts.items(), key=lambda x: (-x[1], x[0]))
            if n >= 20 and ch not in base_set
        ]
        char_tok = CharTokenizer(base_itos + extra_chars)
        print(f"  Extended char vocab: {len(base_itos)} -> {char_tok.vocab_size} (+{len(extra_chars)} chars: {extra_chars})", file=sys.stderr)
    else:
        char_tok = CharTokenizer.build(char_counts, min_freq=20)
    char_path = out_dir / "char_vocab.json"
    char_tok.save(char_path)

    word_tok = WordTokenizer.build(word_counts, max_vocab=50_000, min_freq=5)
    word_path = out_dir / "word_vocab.json"
    word_tok.save(word_path)
    print(f"  Saved char ({char_tok.vocab_size}) & word ({word_tok.vocab_size}) vocabs.", file=sys.stderr)

    # 2. Shared SentencePiece BPE & Unigram
    bpe_prefix = out_dir / f"sp_bpe_{args.sp_vocab // 1000}k"
    uni_prefix = out_dir / f"sp_unigram_{args.sp_vocab // 1000}k"

    t1 = time.time()
    train_sp(joint_txt, bpe_prefix, "bpe", args.sp_vocab)
    print(f"  Trained {bpe_prefix.name}.model in {time.time()-t1:.1f}s", file=sys.stderr)

    t2 = time.time()
    train_sp(joint_txt, uni_prefix, "unigram", args.sp_vocab)
    print(f"  Trained {uni_prefix.name}.model in {time.time()-t2:.1f}s", file=sys.stderr)

    os.remove(joint_txt)

    # 3. Benchmark all 4 tokenizers on 2,000 dev lines
    dev_pairs: list[tuple[str, str]] = []
    with open(args.dev, encoding="utf-8") as f:
        for raw in f:
            doc = json.loads(raw)
            sl = [preprocess_src_line(x) for x in doc["Franco"].replace("\r", "").split("\n") if x.strip()]
            tgt_fn = (lambda s: s.replace("\r", "").strip()) if args.keep_tashkeel else clean_tgt_line
            tl = [tgt_fn(x) for x in doc["Egyptian"].replace("\r", "").split("\n") if x.strip()]
            for a, b in zip(sl, tl):
                dev_pairs.append((a, b))
                if len(dev_pairs) >= 2000:
                    break
            if len(dev_pairs) >= 2000:
                break

    results = []
    for name, path in [
        (f"sp_bpe_{args.sp_vocab // 1000}k", bpe_prefix.with_suffix(".model")),
        (f"sp_unigram_{args.sp_vocab // 1000}k", uni_prefix.with_suffix(".model")),
        ("char", char_path),
        ("word", word_path),
    ]:
        tok = load_tokenizer(path)
        results.append(benchmark_tokenizer(name, tok, dev_pairs))

    # Also test BPE-dropout sampling sanity
    bpe_tok = load_tokenizer(bpe_prefix.with_suffix(".model"))
    sample_s = "ana 3ayez aroo7 el gam3a ma3 OpenJDK 2024"
    det_ids = bpe_tok.encode(sample_s, sampling=False)
    drop_ids = bpe_tok.encode(sample_s, sampling=True, alpha=0.1)
    assert bpe_tok.decode(det_ids) == sample_s
    assert bpe_tok.decode(drop_ids) == sample_s

    report = {
        "sampled_train_pairs": written_pairs,
        "dev_lines_benchmarked": len(dev_pairs),
        "benchmarks": results,
        "bpe_dropout_sanity": {
            "input": sample_s,
            "deterministic_pieces": [bpe_tok.sp.id_to_piece(i) for i in det_ids],
            "dropout_p0.1_pieces": [bpe_tok.sp.id_to_piece(i) for i in drop_ids],
        },
    }
    (out_dir / "tokenizer_benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
