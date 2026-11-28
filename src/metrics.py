"""Evaluation metrics: Character Error Rate (CER), Word Error Rate (WER), and Exact Match."""

from __future__ import annotations

from typing import Sequence
import jiwer
import rapidfuzz.distance.Levenshtein as lev


def compute_cer(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Computes Character Error Rate (CER).

    CER = sum(Levenshtein_distance(pred_i, ref_i)) / sum(len(ref_i))
    """
    total_dist = 0
    total_ref_len = 0

    for pred, ref in zip(predictions, references):
        pred_str = str(pred) if pred is not None else ""
        ref_str = str(ref) if ref is not None else ""
        dist = lev.distance(pred_str, ref_str)
        total_dist += dist
        total_ref_len += max(len(ref_str), 1)

    return total_dist / max(total_ref_len, 1)


def compute_wer(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Computes Word Error Rate (WER) using jiwer."""
    preds = [str(p).strip() if p else "" for p in predictions]
    refs = [str(r).strip() if r else "" for r in references]

    # Filter out cases where ref is completely empty
    valid_pairs = [(p, r) for p, r in zip(preds, refs) if len(r) > 0]
    if not valid_pairs:
        return 0.0

    valid_preds, valid_refs = zip(*valid_pairs)
    try:
        return float(jiwer.wer(list(valid_refs), list(valid_preds)))
    except Exception:
        # Fallback to token-level Levenshtein
        total_dist = 0
        total_words = 0
        for p, r in zip(valid_preds, valid_refs):
            p_words = p.split()
            r_words = r.split()
            total_dist += lev.distance(p_words, r_words)
            total_words += max(len(r_words), 1)
        return total_dist / max(total_words, 1)


def compute_exact_match(
    predictions: Sequence[str], references: Sequence[str]
) -> float:
    """Computes exact-match accuracy percentage."""
    if not predictions:
        return 0.0
    matches = sum(
        1
        for p, r in zip(predictions, references)
        if str(p).strip() == str(r).strip()
    )
    return matches / len(predictions)


def compute_all_metrics(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, float]:
    """Computes all three project metrics.

    Returns:
        Dictionary with 'cer', 'wer', 'exact_match'.
    """
    return {
        "cer": compute_cer(predictions, references),
        "wer": compute_wer(predictions, references),
        "exact_match": compute_exact_match(predictions, references),
    }
