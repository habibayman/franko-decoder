import numpy as np
from rapidfuzz.distance import Levenshtein


def _softmax(vals: np.ndarray) -> np.ndarray:
    x = vals - np.max(vals)
    e = np.exp(np.clip(x, -40.0, 0.0))
    return e / (e.sum() + 1e-12)


def mbr_select(
    src: str,
    cands: list[str],
    model_scores: list[list[float]],
    weights: list[float] | None = None,
    length_guard: bool = True,
    min_src_len: int = 40,
    min_ratio: float = 0.60,
    max_ratio: float = 1.05,
    ok_lo: float = 0.65,
    ok_hi: float = 1.00,
) -> tuple[str, bool]:
    """Closed-form Levenshtein Minimum Bayes Risk selection with optional length guard.

    Each model supplies per-character mean log-probabilities over `cands`; sequence
    log-probabilities are restored via *(len(cand) + 1) and combined with `weights`
    (defaults to equal weights across all models).
    """
    if len(cands) == 1:
        return cands[0], False

    n_models = len(model_scores)
    if weights is None:
        weights = [1.0 / n_models] * n_models

    lens = np.array([len(t) for t in cands], dtype=float) + 1.0
    comb = sum(w * np.array(sc, dtype=float) * lens for w, sc in zip(weights, model_scores))
    probs = _softmax(comb)
    dist = np.array([[Levenshtein.distance(a, b) for b in cands] for a in cands], dtype=float)
    pick = cands[int(np.argmin(dist @ probs))]

    fired = False
    if length_guard and len(src) >= min_src_len:
        ratio = len(pick) / len(src)
        if ratio < min_ratio or ratio > max_ratio:
            ok = [j for j, t in enumerate(cands) if ok_lo <= (len(t) / len(src)) <= ok_hi]
            if ok:
                pick = cands[max(ok, key=lambda j: comb[j])]
                fired = True
    return pick, fired
