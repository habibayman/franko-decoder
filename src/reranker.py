"""
Bidirectional L2R + R2L candidate scoring, relative feature engineering,
document-grouped GBDT reranker training, and paired bootstrap evaluation.
"""
from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import HistGradientBoostingRegressor

from src.dataset import pad_batch
from src.metrics import compute_metrics
from src.preprocessing import rejoin_doc_from_chunks, strip_tashkeel_and_tatweel
from src.tokenizers import BOS_ID, EOS_ID, PAD_ID, BaseTokenizer


def decode_pred_ids(tokenizer: BaseTokenizer, ids: Sequence[int], reverse_target: bool = False) -> str:
    """Decode generated token IDs, trimming at EOS and reversing if trained R2L."""
    if not reverse_target:
        return tokenizer.decode(list(ids))
    clean: list[int] = []
    for tok_i in ids:
        tok_i = int(tok_i)
        if tok_i == EOS_ID:
            break
        if tok_i in (PAD_ID, BOS_ID):
            continue
        clean.append(tok_i)
    return tokenizer.decode(clean[::-1])


def _max_run(text: str) -> int:
    best = cur = 0
    prev = None
    for ch in text:
        cur = cur + 1 if ch == prev else 1
        prev = ch
        if cur > best:
            best = cur
    return best


def _softmax(vals: np.ndarray) -> np.ndarray:
    x = vals - np.max(vals)
    e = np.exp(np.clip(x, -40.0, 0.0))
    return e / (e.sum() + 1e-12)


def _margin(vals: np.ndarray) -> float:
    if len(vals) < 2:
        return 0.0
    s = np.sort(vals)
    return float(s[-1] - s[-2])


@torch.no_grad()
def score_candidates_seq2seq(
    model: nn.Module,
    tokenizer: BaseTokenizer,
    srcs: Sequence[str],
    cands: Sequence[str],
    device: torch.device,
    *,
    reverse_target: bool = False,
    max_seq_len: int = 512,
    max_tokens: int = 16384,
    fp16: bool = True,
) -> list[float]:
    """
    Batched teacher-forced mean log-probability per target token (including EOS).
    Automatically reverses inner target token IDs when reverse_target=True.
    """
    model.eval()
    n = len(srcs)
    if n == 0:
        return []

    encoded_pairs: list[tuple[list[int], list[int]]] = []
    for s, t in zip(srcs, cands):
        s_ids = tokenizer.encode(s, add_bos=False, add_eos=True)[:max_seq_len]
        if not s_ids:
            s_ids = [EOS_ID]
        t_inner = tokenizer.encode(t, add_bos=False, add_eos=False)[: max_seq_len - 2]
        if reverse_target:
            t_inner = t_inner[::-1]
        t_ids = [BOS_ID] + t_inner + [EOS_ID]
        encoded_pairs.append((s_ids, t_ids))

    order = sorted(range(n), key=lambda i: len(encoded_pairs[i][0]) + len(encoded_pairs[i][1]))
    out = [0.0] * n
    use_amp = fp16 and device.type == "cuda"

    # Build dynamic token-budget batches
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_ms = cur_mt = 0
    for i in order:
        ls, lt = len(encoded_pairs[i][0]), len(encoded_pairs[i][1])
        nms, nmt = max(cur_ms, ls), max(cur_mt, lt)
        if cur and (len(cur) + 1) * (nms + nmt) > max_tokens:
            batches.append(cur)
            cur = [i]
            cur_ms, cur_mt = ls, lt
        else:
            cur.append(i)
            cur_ms, cur_mt = nms, nmt
    if cur:
        batches.append(cur)

    for grp in batches:
        src_t = pad_batch([encoded_pairs[i][0] for i in grp], PAD_ID).to(device)
        tgt_t = pad_batch([encoded_pairs[i][1] for i in grp], PAD_ID).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(src_t, tgt_t[:, :-1])
        logp = logits.float().log_softmax(dim=-1).gather(-1, tgt_t[:, 1:, None]).squeeze(-1)
        mask = tgt_t[:, 1:].ne(PAD_ID)
        avg = ((logp * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).tolist()
        for i, val in zip(grp, avg):
            out[i] = float(val)

    return out


@torch.no_grad()
def score_candidates_ctc(
    model: nn.Module,
    tokenizer: BaseTokenizer,
    srcs: Sequence[str],
    cand_lists: Sequence[Sequence[str]],
    device: torch.device,
    *,
    max_seq_len: int = 512,
    batch_lines: int = 64,
    fp16: bool = True,
) -> list[list[float]]:
    """
    Monotonic BiLSTM-CTC forward-backward mean log-likelihood per target token
    for each candidate in `cand_lists[i]` given `srcs[i]`.
    """
    model.eval()
    n = len(srcs)
    if n == 0:
        return []

    encoded_srcs = [tokenizer.encode(s, add_bos=False, add_eos=True)[:max_seq_len] or [EOS_ID] for s in srcs]
    order = sorted(range(n), key=lambda i: len(encoded_srcs[i]))
    out: list[list[float]] = [[] for _ in range(n)]
    use_amp = fp16 and device.type == "cuda"

    for pos in range(0, n, batch_lines):
        grp = order[pos : pos + batch_lines]
        src_t = pad_batch([encoded_srcs[i] for i in grp], PAD_ID).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            lp, in_lens = model.logprobs(src_t)

        row_idx: list[int] = []
        tgts: list[list[int]] = []
        lens: list[int] = []
        for local_r, i in enumerate(grp):
            for txt in cand_lists[i]:
                ids = [t for t in tokenizer.encode(txt, add_bos=False, add_eos=False)[:max_seq_len] if t != PAD_ID]
                if not ids:
                    ids = [EOS_ID]
                row_idx.append(local_r)
                tgts.append(ids)
                lens.append(len(ids))

        if not row_idx:
            for i in grp:
                out[i] = []
            continue

        max_t = max(lens)
        y = torch.tensor([t + [PAD_ID] * (max_t - len(t)) for t in tgts], dtype=torch.long, device=device)
        rows_t = torch.tensor(row_idx, dtype=torch.long, device=device)
        ln_t = torch.tensor(lens, dtype=torch.long, device=device)
        nll = F.ctc_loss(
            lp[rows_t].transpose(0, 1),
            y,
            in_lens[rows_t],
            ln_t,
            blank=PAD_ID,
            reduction="none",
            zero_infinity=True,
        )
        per_char = (-nll / (ln_t.float() + 1.0)).tolist()
        # Guard against rare zero-length/impossible alignments producing -inf/nan
        per_char = [float(v) if np.isfinite(v) else -20.0 for v in per_char]

        c_pos = 0
        for i in grp:
            nc = len(cand_lists[i])
            out[i] = per_char[c_pos : c_pos + nc]
            c_pos += nc

    return out


def filter_candidate_indices(row: dict, l2r_beam: int, r2l_beam: int) -> list[int]:
    """
    Filter a cached (l2r_beam_max, r2l_beam_max) candidate row down to a smaller
    (l2r_beam, r2l_beam) subset for fast offline beam-combo ablations.
    Always keeps CTC-proposed candidates when present.
    """
    idx: list[int] = []
    l2r_ranks = row["l2r_rank"]
    r2l_ranks = row["r2l_rank"]
    is_ctc_list = row.get("is_ctc")
    for j in range(len(row["cands"])):
        in_l2r = 0 <= l2r_ranks[j] < l2r_beam
        in_r2l = 0 <= r2l_ranks[j] < r2l_beam
        in_ctc = bool(is_ctc_list[j]) if is_ctc_list is not None else False
        if in_l2r or in_r2l or in_ctc:
            idx.append(j)
    if not idx and row["cands"]:
        idx = [0]
    return idx


def build_bidir_features(row: dict, idx: Sequence[int] | None = None) -> np.ndarray:
    """
    Build within-line relative features for 2-judge (L2R + R2L -> 34 features)
    or 3-judge (L2R + R2L + BiLSTM-CTC -> 43 features) reranking.
    Adapted from Ahmed's feat/bidir-ensemble features.py.
    """
    if idx is None:
        idx = list(range(len(row["cands"])))
    cands = [row["cands"][j] for j in idx]
    src = row["src"]
    lsrc = max(1, len(src))
    src_run = _max_run(src)
    has_ctc = "ctc" in row and row["ctc"] is not None

    z = np.array([row["l2r"][j] for j in idx], dtype=np.float64)
    rv = np.array([row["r2l"][j] for j in idx], dtype=np.float64)
    lens = np.array([len(t) for t in cands], dtype=np.float64)

    # Unnormalized sequence log-probs alongside per-char averages
    z_s = z * (lens + 1.0)
    r_s = rv * (lens + 1.0)
    if has_ctc:
        c = np.array([row["ctc"][j] for j in idx], dtype=np.float64)
        c_s = c * (lens + 1.0)
        tot = 2.0 * z + 2.0 * rv + 0.3 * c
        tot_s = 2.0 * z_s + 2.0 * r_s + 0.3 * c_s
        gc, gc_s = c - c.max(), c_s - c_s.max()
        pc = _softmax(c_s)
        mc = _margin(c_s)
        i_c = int(np.argmax(c))
        p_blend = _softmax(0.45 * z_s + 0.45 * r_s + 0.10 * c_s)
    else:
        tot = 2.0 * z + 2.0 * rv
        tot_s = 2.0 * z_s + 2.0 * r_s
        p_blend = _softmax(0.5 * z_s + 0.5 * r_s)

    # Gaps relative to the top-scoring candidate on this chunk
    gz, gr = z - z.max(), rv - rv.max()
    gz_s, gr_s = z_s - z_s.max(), r_s - r_s.max()
    gtot, gtot_s = tot - tot.max(), tot_s - tot_s.max()

    # Softmax posteriors and top-1 vs top-2 margins
    pz, pr = _softmax(z_s), _softmax(r_s)
    mz, mr = _margin(z_s), _margin(r_s)

    # Pairwise edit distances and posterior-weighted soft-MBR consensus
    dist = np.array([[Levenshtein.distance(x, y) for y in cands] for x in cands], dtype=np.float64)
    i_z = int(np.argmax(z))
    i_r = int(np.argmax(rv))
    i_tot = int(np.argmax(tot))
    mbr_b = dist @ p_blend
    mbr_bg = mbr_b - mbr_b.min()
    mbr_z = dist @ pz
    mbr_r = dist @ pr

    # Surface guards for repetition loops, extra tanween, and spacing
    tanween = np.array([t.count("ً") + t.count("ٍ") + t.count("ٌ") for t in cands], dtype=np.float64)
    tanween_g = tanween - tanween.min()
    runs = np.array([_max_run(t) for t in cands], dtype=np.float64)
    spaces = np.array([t.count(" ") for t in cands], dtype=np.float64)

    l2r_ranks = row["l2r_rank"]
    r2l_ranks = row["r2l_rank"]
    is_ctc_list = row.get("is_ctc")

    feats: list[list[float]] = []
    for k, j in enumerate(idx):
        zr = float(l2r_ranks[j]) if l2r_ranks[j] >= 0 else np.nan
        rr = float(r2l_ranks[j]) if r2l_ranks[j] >= 0 else np.nan
        in_z = int(l2r_ranks[j] >= 0)
        in_r = int(r2l_ranks[j] >= 0)
        is_c = int(is_ctc_list[j]) if (has_ctc and is_ctc_list is not None) else 0
        n_gen = float(in_z + in_r + is_c)
        n_top1 = float((l2r_ranks[j] == 0) + (r2l_ranks[j] == 0) + is_c)
        vec = [
            gz[k], gr[k], gtot[k], 0.5 * (gz[k] + gr[k]),
            gz_s[k], gr_s[k], gtot_s[k], 0.5 * (gz_s[k] + gr_s[k]),
            pz[k], pr[k], p_blend[k], mz, mr,
            gz[k] - gr[k], gz_s[k] - gr_s[k],
            zr, rr, float(in_r), n_gen, n_top1,
            float(k == i_z), float(k == i_r), float(k == i_tot),
            dist[k, i_z], dist[k, i_r], dist[k, i_tot],
            mbr_bg[k], mbr_z[k], mbr_r[k],
            lens[k] / lsrc, lens[k] - lens[i_tot], runs[k] - src_run,
            tanween_g[k], spaces[k] - spaces[i_tot],
        ]
        if has_ctc:
            vec.extend([
                gc[k], gc_s[k], pc[k], mc,
                gz[k] - gc[k], gr[k] - gc[k],
                float(is_c), float(k == i_c), dist[k, i_c],
            ])
        feats.append(vec)
    return np.array(feats, dtype=np.float32)


DEFAULT_GBDT_GRID = [
    dict(loss="squared_error", max_iter=it, learning_rate=lr, max_leaf_nodes=lf, l2_regularization=l2)
    for it in (200, 400)
    for lr in (0.03, 0.05)
    for lf in (15, 31)
    for l2 in (1.0, 5.0)
]


def make_doc_folds(doc_ids: Sequence[str], n_folds: int = 5, seed: int = 42) -> list[list[str]]:
    """Deterministically partition unique doc_ids into n_folds document-disjoint folds."""
    uniq = sorted(set(str(d) for d in doc_ids))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    return [uniq[i::n_folds] for i in range(n_folds)]


def fit_gbdt_cv(
    aligned_rows: Sequence[dict],
    folds: Sequence[Sequence[str]],
    *,
    l2r_beam: int,
    r2l_beam: int,
    grid: Sequence[dict] = DEFAULT_GBDT_GRID,
) -> tuple[HistGradientBoostingRegressor, dict, float]:
    """
    Select GBDT hyperparams by document-grouped CV minimizing corpus CER on regret targets
    (edits - min_edits per line), then refit on all `aligned_rows`.
    """
    filtered_idx = [filter_candidate_indices(r, l2r_beam, r2l_beam) for r in aligned_rows]
    feats = [build_bidir_features(r, idx) for r, idx in zip(aligned_rows, filtered_idx)]
    targets: list[np.ndarray] = []
    for r, idx in zip(aligned_rows, filtered_idx):
        dists = [Levenshtein.distance(r["cands"][j], r["ref"]) for j in idx]
        best_d = min(dists)
        targets.append(np.array([d - best_d for d in dists], dtype=np.float32))

    X = np.vstack(feats)
    y = np.concatenate(targets)
    row_doc = np.concatenate([np.full(len(idx), str(r["doc_id"])) for r, idx in zip(aligned_rows, filtered_idx)])
    total_chars = sum(len(r["ref"]) for r in aligned_rows)

    best_cer = float("inf")
    best_cfg = dict(grid[0])

    for cfg in grid:
        errs = 0
        for val_docs in folds:
            val_set = set(str(d) for d in val_docs)
            tr_mask = ~np.isin(row_doc, list(val_set))
            model = HistGradientBoostingRegressor(**cfg, random_state=0)
            model.fit(X[tr_mask], y[tr_mask])
            val_idx = [i for i, r in enumerate(aligned_rows) if str(r["doc_id"]) in val_set]
            if not val_idx:
                continue
            Xv = np.vstack([feats[i] for i in val_idx])
            pv = model.predict(Xv)
            pos = 0
            for i in val_idx:
                idx = filtered_idx[i]
                n = len(idx)
                pick_j = idx[int(np.argmin(pv[pos : pos + n]))]
                errs += Levenshtein.distance(aligned_rows[i]["cands"][pick_j], aligned_rows[i]["ref"])
                pos += n
        cer = errs / max(1, total_chars)
        if cer < best_cer:
            best_cer = cer
            best_cfg = dict(cfg)

    final_model = HistGradientBoostingRegressor(**best_cfg, random_state=0)
    final_model.fit(X, y)
    return final_model, best_cfg, best_cer


def predict_reranked_chunks(
    model: HistGradientBoostingRegressor,
    rows: Sequence[dict],
    *,
    l2r_beam: int,
    r2l_beam: int,
) -> list[str]:
    """Select the lowest-predicted-regret candidate for every chunk row."""
    filtered_idx = [filter_candidate_indices(r, l2r_beam, r2l_beam) for r in rows]
    feats = [build_bidir_features(r, idx) for r, idx in zip(rows, filtered_idx)]
    X = np.vstack(feats)
    preds = model.predict(X)
    out: list[str] = []
    pos = 0
    for r, idx in zip(rows, filtered_idx):
        n = len(idx)
        pick_j = idx[int(np.argmin(preds[pos : pos + n]))]
        out.append(r["cands"][pick_j])
        pos += n
    return out


def rejoin_and_evaluate_docs(
    docs: Sequence[dict],
    doc_layouts: Sequence[tuple[int, int, list]],
    chunk_preds: Sequence[str],
    *,
    keep_tashkeel: bool = True,
) -> tuple[dict, list[str]]:
    """Rejoin chunk predictions into full documents and compute corpus metrics."""
    pred_docs: list[str] = []
    ref_docs: list[str] = []
    for doc, (start, end, layout) in zip(docs, doc_layouts):
        pred_doc = rejoin_doc_from_chunks(list(chunk_preds[start:end]), layout)
        pred_docs.append(pred_doc)
        if keep_tashkeel:
            ref_docs.append(doc["Egyptian"])
        else:
            ref_docs.append(strip_tashkeel_and_tatweel(doc["Egyptian"]))
    eval_preds = pred_docs if keep_tashkeel else [strip_tashkeel_and_tatweel(p) for p in pred_docs]
    return compute_metrics(eval_preds, ref_docs), pred_docs


def paired_bootstrap_cer(
    preds_new: Sequence[str],
    preds_base: Sequence[str],
    refs: Sequence[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired document-level bootstrap 95% CI for (CER_new - CER_base) in percentage points."""
    n = len(refs)
    ed_new = np.array([Levenshtein.distance(p, r) for p, r in zip(preds_new, refs)], dtype=np.float64)
    ed_base = np.array([Levenshtein.distance(p, r) for p, r in zip(preds_base, refs)], dtype=np.float64)
    lens = np.array([len(r) for r in refs], dtype=np.float64)

    obs_diff = (ed_new.sum() - ed_base.sum()) / max(1.0, lens.sum()) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = (ed_new[idx].sum(axis=1) - ed_base[idx].sum(axis=1)) / np.maximum(1.0, lens[idx].sum(axis=1)) * 100.0
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff_pts": round(float(obs_diff), 4),
        "ci95_lo_pts": round(float(lo), 4),
        "ci95_hi_pts": round(float(hi), 4),
    }
