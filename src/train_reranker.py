import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_features
from lm import load_lm
from models import load_checkpoint
from pipeline import BidirEnsemble


def fit_gbdt_cv(rows, folds):
    # target is extra character edits relative to the best candidate on each line
    feats = [build_features(r) for r in rows]
    targets = []
    for r in rows:
        dists = [Levenshtein.distance(c, r["ref"]) for c in r["cands"]]
        best_d = min(dists)
        targets.append(np.array([d - best_d for d in dists], dtype=np.float32))

    X = np.vstack(feats)
    y = np.concatenate(targets)
    row_doc = np.concatenate([np.full(len(r["cands"]), r["doc"]) for r in rows])

    grid = [
        dict(loss="squared_error", max_iter=it, learning_rate=lr, max_leaf_nodes=lf, l2_regularization=l2)
        for it in (200, 400)
        for lr in (0.03, 0.05)
        for lf in (15, 31)
        for l2 in (1.0, 5.0)
    ]

    # select hyperparams by corpus cer across document-grouped folds
    best_cer, best_cfg = 1e9, None
    total_chars = sum(len(r["ref"]) for r in rows)
    for cfg in grid:
        errs = 0
        for val_docs in folds:
            val_set = set(val_docs)
            tr_mask = ~np.isin(row_doc, val_docs)
            model = HistGradientBoostingRegressor(**cfg, random_state=0)
            model.fit(X[tr_mask], y[tr_mask])
            val_idx = [i for i, r in enumerate(rows) if r["doc"] in val_set]
            Xv = np.vstack([feats[i] for i in val_idx])
            pv = model.predict(Xv)
            pos = 0
            for i in val_idx:
                n = len(feats[i])
                pick = rows[i]["cands"][int(np.argmin(pv[pos:pos + n]))]
                errs += Levenshtein.distance(pick, rows[i]["ref"])
                pos += n
        cer = errs / total_chars
        if cer < best_cer:
            best_cer, best_cfg = cer, cfg

    final_model = HistGradientBoostingRegressor(**best_cfg, random_state=0)
    final_model.fit(X, y)
    return final_model, best_cfg, best_cer


def main():
    parser = argparse.ArgumentParser(description="Train the GBDT re-ranker on document-disjoint dev lines.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--l2r", required=True)
    parser.add_argument("--r2l", required=True)
    parser.add_argument("--ctc", required=True)
    parser.add_argument("--lm", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--beam", type=int, default=5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = [json.loads(line) for line in open(args.data, encoding="utf-8")]

    # reuse bidirensemble scoring without loading an existing reranker
    ens = object.__new__(BidirEnsemble)
    ens.device = device
    ens.beam = args.beam
    ens.arabic_only = True
    ens.l2r = load_checkpoint(args.l2r, device)[:3]
    ens.r2l = load_checkpoint(args.r2l, device)[:3]
    ens.ctc = load_checkpoint(args.ctc, device)[:3]
    ens.lm = load_lm(args.lm)

    rows = ens.score_candidates([(d["src"], "") for d in items])
    for r, d in zip(rows, items):
        r["ref"] = d["tgt"]
        r["doc"] = d.get("doc", d.get("id"))

    docs = np.unique([r["doc"] for r in rows])
    rng = np.random.RandomState(0)
    rng.shuffle(docs)
    folds = np.array_split(docs, 5)

    model, cfg, cv_cer = fit_gbdt_cv(rows, folds)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump({"model": model, "setting": cfg, "cv_cer": cv_cer}, f)
    print(f"Saved {args.out} | 5-fold CV CER={cv_cer*100:.3f}% | {cfg}")


if __name__ == "__main__":
    main()
