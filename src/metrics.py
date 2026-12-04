"""
Exact evaluation metrics for Franco -> Egyptian Arabic transliteration:
  - Corpus CER (primary competitive ranking metric): sum(edit_dist) / sum(len(ref))
  - Macro CER: mean of per-document CER
  - Corpus WER: sum(word_edit_dist) / sum(len(ref_words))
  - Exact-Match Accuracy: fraction of documents where pred == ref
"""
from __future__ import annotations

from rapidfuzz.distance import Levenshtein


def compute_metrics(preds: list[str], refs: list[str]) -> dict[str, float | int]:
    if len(preds) != len(refs):
        raise ValueError(f"Length mismatch: {len(preds)} preds vs {len(refs)} refs")
    if not refs:
        raise ValueError("Empty evaluation set")

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact_matches = 0
    macro_cer_sum = 0.0

    for pred, ref in zip(preds, refs):
        c_dist = Levenshtein.distance(pred, ref)
        c_len = len(ref)
        total_char_edits += c_dist
        total_ref_chars += c_len
        macro_cer_sum += (c_dist / c_len) if c_len > 0 else (0.0 if len(pred) == 0 else 1.0)

        p_words = pred.split()
        r_words = ref.split()
        w_dist = Levenshtein.distance(p_words, r_words)
        total_word_edits += w_dist
        total_ref_words += len(r_words)

        if pred == ref:
            exact_matches += 1

    n = len(refs)
    return {
        "n_docs": n,
        "cer": total_char_edits / max(1, total_ref_chars),
        "macro_cer": macro_cer_sum / n,
        "wer": total_word_edits / max(1, total_ref_words),
        "exact_match": exact_matches / n,
        "total_char_edits": total_char_edits,
        "total_ref_chars": total_ref_chars,
        "total_word_edits": total_word_edits,
        "total_ref_words": total_ref_words,
    }
